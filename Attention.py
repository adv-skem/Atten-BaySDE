import torch
import torch.nn as nn
class SingleHeadAttention(nn.Module):
    def __init__(self, nvar, input_dim, emb_dim, use_LN=False, proj_dim=None,
                 rk_order=1, mode="explicit"):
        super(SingleHeadAttention, self).__init__()
        self.input_dim = input_dim
        self.emb_dim = emb_dim
        self.nvar = nvar
        self.use_LN = use_LN
        self.rk_order = rk_order
        self.mode = mode
        self.proj_dim = proj_dim if proj_dim is not None else nvar

        # === 注意力参数 ===
        self.E = nn.Parameter(torch.randn(self.nvar, self.emb_dim))
        self.query_linear = nn.Linear(input_dim + emb_dim, self.proj_dim, bias=False)
        self.key_linear = nn.Linear(input_dim + emb_dim, self.proj_dim, bias=False)
        self.layer_norm1 = nn.LayerNorm(input_dim + emb_dim)
        self.layer_norm2 = nn.LayerNorm(input_dim)

        # === 学习权重 ===
        self.alpha = nn.Parameter(torch.tensor(0.5))  # 扩散部分权重
        self.beta = nn.Parameter(torch.tensor(0.5))   # 对流部分权重

    def rk_step(self, A, values, order=1, dt=1.0):
        if order == 1:
            return values + dt * torch.matmul(A, values)
        elif order == 2:
            k1 = torch.matmul(A, values)
            k2 = torch.matmul(A, values + 0.5 * dt * k1)
            return values + dt * k2
        elif order == 3:
            k1 = torch.matmul(A, values)
            k2 = torch.matmul(A, values + 0.5 * dt * k1)
            k3 = torch.matmul(A, values - dt * k1 + 2 * dt * k2)
            return values + (dt / 6.0) * (k1 + 4 * k2 + k3)
        elif order == 4:
            k1 = torch.matmul(A, values)
            k2 = torch.matmul(A, values + 0.5 * dt * k1)
            k3 = torch.matmul(A, values + 0.5 * dt * k2)
            k4 = torch.matmul(A, values + dt * k3)
            return values + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
        else:
            raise ValueError(f"Unsupported RK order: {order}")

    def implicit_step(self, A, values, dt=1.0, method="crank_nicolson"):
        I = torch.eye(A.size(-1), device=A.device).unsqueeze(0)
        if method == "backward_euler":
            M = I - dt * A
            x_next = torch.linalg.solve(M, values)
        elif method == "crank_nicolson":
            M1 = I - 0.5 * dt * A
            M2 = torch.matmul(I + 0.5 * dt * A, values)
            x_next = torch.linalg.solve(M1, M2)
        else:
            raise ValueError(f"Unsupported implicit method: {method}")
        return x_next
    # def implicit_step(self, A, values, values_prev=None, dt=1.0, method="crank_nicolson"):
    #     """
    #     A: (B, N, N)
    #     values: (B, N, H)         # x^n
    #     values_prev: (B, N, H)    # x^{n-1}, only for BDF2
    #     """
    #     B, N, _ = A.shape
    #     I = torch.eye(N, device=A.device).unsqueeze(0)

    #     if method == "backward_euler":
    #         M = I - dt * A
    #         x_next = torch.linalg.solve(M, values)

    #     elif method == "crank_nicolson":
    #         M1 = I - 0.5 * dt * A
    #         M2 = torch.matmul(I + 0.5 * dt * A, values)
    #         x_next = torch.linalg.solve(M1, M2)

    #     elif method == "bdf2":
    #         # BDF2: (3/2 I - dt A) x^{n+1} = 2 x^n - 1/2 x^{n-1}
    #         if values_prev is None:
    #             raise ValueError("BDF2 requires values_prev (x^{n-1}).")
    #         M = 1.5 * I - dt * A
    #         rhs = 2.0 * values - 0.5 * values_prev
    #         x_next = torch.linalg.solve(M, rhs)

    #     else:
    #         raise ValueError(f"Unsupported implicit method: {method}")

    #     return x_next


    def forward(self, x):
        batch_size, nvar, input_dim = x.size()
        embedding_batch = self.E.unsqueeze(0).expand(batch_size, -1, -1)
        x_with_embedding = torch.cat((x, embedding_batch), -1)
        if self.use_LN:
            x_with_embedding = self.layer_norm1(x_with_embedding)

        queries = self.query_linear(x_with_embedding)
        keys = self.key_linear(x_with_embedding)
        A = torch.matmul(queries, keys.transpose(-2, -1))
        values = x_with_embedding[:, :, :input_dim]

        # === 分解 A ===
        sym = 0.5 * (A + A.transpose(-2, -1))        # 对称部分
        antisym = 0.5 * (A - A.transpose(-2, -1))    # 反对称部分

        # === 非线性处理 ===
        sym_stable = torch.softmax(sym, dim=-1)   # 稳定化
        eps = 1e-6
        eye = torch.eye(nvar, device=A.device).unsqueeze(0).expand_as(antisym)
        J = torch.ones_like(antisym) / nvar
        antisym_rot = torch.softmax(antisym + eps * eye, dim=-1) - J  # 旋转化

        # === 合成算子 ===
        A_eff = self.alpha * sym_stable + self.beta * antisym_rot
        dt = 1.0
        # === 时间推进 ===
        if self.mode == "explicit":
            attended_values = self.rk_step(A_eff, values, order=self.rk_order, dt=1.0)
        else:
            # attended_values = self.implicit_step(A_eff, values, dt=1.0, method="crank_nicolson")
            # 你可以在这里选择 implicit_method: "backward_euler" / "crank_nicolson" / "bdf2"
            implicit_method = "bdf2"

            if implicit_method == "bdf2":
                # 构造 values_prev（窗口内近似上一状态）
                values_prev = torch.roll(values, shifts=1, dims=-1)
                values_prev[..., 0] = values[..., 0]  # 边界处理：第一步复制
                attended_values = self.implicit_step(A_eff, values, values_prev=values_prev, dt=dt, method="bdf2")
            else:
                attended_values = self.implicit_step(A_eff, values, dt=dt, method=implicit_method)

        if self.use_LN:
            attended_values = self.layer_norm2(attended_values)

        # === 源项 (保持原始) ===
        source_term = attended_values - torch.matmul(sym + antisym, values)

        return torch.unsqueeze(attended_values[:, :, -1], 2), A, sym_stable, antisym_rot, source_term