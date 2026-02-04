
import scipy.io
import h5py
import numpy as np
import torch
import os
import matplotlib.pyplot as plt
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score
from tqdm import tqdm

# =========================
# 路径 & 参数（保持不变）
# =========================
path = "./02_lr_NetFormer_BDFSDE_REST1_CN"
os.makedirs(path, exist_ok=True)

H = 8
num_epochs = 800
batch_size = 80
lr = 1e-3
seeds = np.arange(1)
DT = 1.0   # 与原实验一致（隐含 dt=1）

# =========================
# 读取数据（保持不变）
# =========================
filepath = "/work/home/scnwxs4bdd/users/shao_yuan/GZX/matfiles1/sub-209228_tc_fc_REST1_r200.mat"

try:
    data = scipy.io.loadmat(filepath)
    i_tc = data["i_tc"]
except NotImplementedError:
    with h5py.File(filepath, "r") as f:
        i_tc = f["i_tc"][:]

i_tc = np.array(i_tc, dtype=np.float32)  # (nvar, T)
nvar, T = i_tc.shape

# =========================
# 标准化（保持不变）
# =========================
i_tc_T = i_tc.T
train_T = int(0.8 * i_tc_T.shape[0])

scaler = StandardScaler()
scaler.fit(i_tc_T[:train_T])
i_tc_T = scaler.transform(i_tc_T)
i_tc = i_tc_T.T.astype(np.float32)

# =========================
# 构造滑动窗口（保持不变）
# =========================
inputs = torch.from_numpy(
    np.stack([i_tc[:, t:t+H] for t in range(T - H)])
).float()                    # (N, nvar, H)

targets = torch.from_numpy(
    np.stack([i_tc[:, t+H] for t in range(T - H)])
).float().unsqueeze(-1)       # (N, nvar, 1)

N = inputs.shape[0]
train_N = int(0.8 * N)

train_dataset = TensorDataset(inputs[:train_N], targets[:train_N])
test_dataset  = TensorDataset(inputs[train_N:], targets[train_N:])

# =========================
# Attention（输出 A）
# =========================
class SingleHeadAttention(nn.Module):
    def __init__(self, nvar, input_dim, emb_dim, use_LN=True):
        super().__init__()
        self.E = nn.Parameter(torch.randn(nvar, emb_dim))
        self.q = nn.Linear(input_dim + emb_dim, nvar, bias=False)
        self.k = nn.Linear(input_dim + emb_dim, nvar, bias=False)
        self.ln1 = nn.LayerNorm(input_dim + emb_dim)
        self.ln2 = nn.LayerNorm(input_dim)

    def forward(self, x):
        B, N, H = x.shape
        emb = self.E.unsqueeze(0).expand(B, -1, -1)
        x_cat = torch.cat([x, emb], dim=-1)
        x_cat = self.ln1(x_cat)

        Q = self.q(x_cat)
        K = self.k(x_cat)

        attn = torch.softmax(
            torch.matmul(Q, K.transpose(-2, -1)) / np.sqrt(N),
            dim=-1
        )  # (B,N,N)

        values = x_cat[:, :, :H]
        out = self.ln2(torch.matmul(attn, values) + values)

        return out[:, :, -1:], attn   # out_last, A

# =========================
# NetFormer-SDE（线性漂移算子 A）
# =========================
class NetFormerSDE(nn.Module):
    def __init__(self, nvar, input_dim, emb_dim):
        super().__init__()
        self.attn = SingleHeadAttention(nvar, input_dim, emb_dim)

        # sigma head（保持原实验逻辑）
        self.sigma_head = nn.Sequential(
            nn.Linear(1, 1),
            nn.Softplus()
        )

        # A 的全局尺度（数值稳定用）
        self.A_scale = nn.Parameter(torch.tensor(0.5))

    def forward(self, x):
        out_last, attn = self.attn(x)     # out_last: (B,N,1), attn: (B,N,N)

        # 线性漂移算子 A
        A = self.A_scale * attn           # (B,N,N)

        sigma = self.sigma_head(out_last) + 1e-4
        return A, sigma, attn

# =========================
# Gaussian NLL（保持不变）
# =========================
def gaussian_nll(y, mean, sigma):
    var = sigma ** 2
    return 0.5 * ((y - mean) ** 2 / var + torch.log(var)).mean()

# =========================
# CN / Backward Euler / BDF2（你给的写法）
# =========================
def implicit_step(A, values, values_prev=None, dt=1.0, method="crank_nicolson"):
    """
    A: (B, N, N)
    values: (B, N, K)         # x^n
    """
    B, N, _ = A.shape
    I = torch.eye(N, device=A.device, dtype=A.dtype).unsqueeze(0).expand(B, -1, -1)

    if method == "backward_euler":
        M = I - dt * A
        x_next = torch.linalg.solve(M, values)

    elif method == "crank_nicolson":
        M1 = I - 0.5 * dt * A
        M2 = torch.matmul(I + 0.5 * dt * A, values)
        x_next = torch.linalg.solve(M1, M2)

    elif method == "bdf2":
        if values_prev is None:
            raise ValueError("BDF2 requires values_prev.")
        M = 1.5 * I - dt * A
        rhs = 2.0 * values - 0.5 * values_prev
        x_next = torch.linalg.solve(M, rhs)

    else:
        raise ValueError(method)

    return x_next


# ======================================================
# BDF2–NetFormer–CDSDE 单文件实验
# （在你原 CN 代码基础上最小改动）
# ======================================================

IMPLICIT_METHOD = "bdf2"   # ← 唯一新增控制项

def train_epoch(loader, model, optimizer, device):
    model.train()
    losses = []
    for x, y in loader:
        x, y = x.to(device), y.to(device)

        A, sigma, _ = model(x)
        x_n   = x[:, :, -1:]       # x^n
        x_nm1 = x[:, :, -2:-1]     # x^{n-1}

        if IMPLICIT_METHOD == "bdf2":
            mean_next = implicit_step(
                A,
                values=x_n,
                values_prev=x_nm1,
                dt=DT,
                method="bdf2"
            )
        else:
            mean_next = implicit_step(
                A, x_n, dt=DT, method=IMPLICIT_METHOD
            )

        loss = gaussian_nll(y, mean_next, sigma)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    return np.mean(losses)


def eval_epoch(loader, model, device):
    model.eval()
    losses = []
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)

            A, sigma, _ = model(x)
            x_n   = x[:, :, -1:]
            x_nm1 = x[:, :, -2:-1]

            if IMPLICIT_METHOD == "bdf2":
                mean_next = implicit_step(
                    A,
                    values=x_n,
                    values_prev=x_nm1,
                    dt=DT,
                    method="bdf2"
                )
            else:
                mean_next = implicit_step(
                    A, x_n, dt=DT, method=IMPLICIT_METHOD
                )

            loss = gaussian_nll(y, mean_next, sigma)
            losses.append(loss.item())
    return np.mean(losses)



# =========================
# 训练（保持不变）
# =========================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

for seed in seeds:
    torch.manual_seed(seed)
    print(f"Seed {seed}")

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader  = DataLoader(test_dataset, batch_size=batch_size)

    model = NetFormerSDE(nvar, H, nvar).to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr)

    train_losses, test_losses = [], []

    for epoch in tqdm(range(num_epochs)):
        train_losses.append(train_epoch(train_loader, model, optimizer, device))
        test_losses.append(eval_epoch(test_loader, model, device))

    # =========================
    # 推断 & 保存
    # =========================
    with torch.no_grad():
        x_test = inputs[train_N:].to(device)
        y_test = targets[train_N:].cpu().numpy()[:, :, 0]

        A, sigma, attn = model(x_test)
        x_last = x_test[:, :, -1:]
        mean_pred = implicit_step(A, x_last, dt=DT).cpu().numpy()[:, :, 0]
        sigma_pred = sigma.cpu().numpy()[:, :, 0]
        attn = attn.cpu().numpy()

        print("R2:", r2_score(y_test, mean_pred))

        np.save(f"{path}/mean_pred_seed{seed}.npy", mean_pred)
        np.save(f"{path}/sigma_pred_seed{seed}.npy", sigma_pred)
        np.save(f"{path}/attn_seed{seed}.npy", attn)

    # =========================
    # 时间序列展示（保持不变）
    # =========================
    roi = 0
    T_plot = 400
    t = np.arange(T_plot)

    plt.figure(figsize=(10,4))
    plt.plot(y_test[-T_plot:, roi], label="GT")
    plt.plot(mean_pred[-T_plot:, roi], "--", label="CN Mean")

    upper = mean_pred[-T_plot:, roi] + 2*sigma_pred[-T_plot:, roi]
    lower = mean_pred[-T_plot:, roi] - 2*sigma_pred[-T_plot:, roi]
    plt.fill_between(t, lower, upper, alpha=0.3)

    plt.legend()
    plt.title(f"CN–SDE Prediction ROI {roi+1}")
    plt.savefig(f"{path}/timeseries_CN_ROI{roi+1}_seed{seed}.png", dpi=300)
    plt.close()
    # =========================
    # 可视化 1：单 ROI 的 σ 时间序列
    # =========================
    roi = 0
    T_plot = 400

    plt.figure(figsize=(10,4))
    plt.plot(sigma_pred[-T_plot:, roi], label="Predicted σ")
    plt.xlabel("Time")
    plt.ylabel("σ (predictive uncertainty)")
    plt.title(f"Predictive Uncertainty (σ) over Time - ROI {roi+1}")
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"{path}/sigma_timeseries_ROI{roi+1}_seed{seed}.png", dpi=300)
    plt.close()
    # =========================
    # 可视化 2：σ 的整体分布（直方图）
    # =========================
    sigma_all = sigma_pred.reshape(-1)

    plt.figure(figsize=(6,4))
    plt.hist(sigma_all, bins=50, density=True, alpha=0.7)
    plt.xlabel("σ")
    plt.ylabel("Density")
    plt.title("Distribution of Predictive Uncertainty (σ)")
    plt.tight_layout()
    plt.savefig(f"{path}/sigma_distribution_seed{seed}.png", dpi=300)
    plt.close()
    # =========================
    # 可视化 3：σ vs |error|
    # =========================
    abs_error = np.abs(mean_pred - y_test)

    plt.figure(figsize=(5,5))
    plt.scatter(
        sigma_pred.reshape(-1),
        abs_error.reshape(-1),
        s=5,
        alpha=0.3
    )
    plt.xlabel("Predicted σ")
    plt.ylabel("|Prediction Error|")
    plt.title("Predictive Uncertainty vs Prediction Error")
    plt.tight_layout()
    plt.savefig(f"{path}/sigma_vs_error_seed{seed}.png", dpi=300)
    plt.close()
    # =========================
    # σ 分位数分组误差分析
    # =========================
    sigma_flat = sigma_pred.reshape(-1)
    error_flat = abs_error.reshape(-1)
    
    quantiles = np.quantile(sigma_flat, [0, 0.25, 0.5, 0.75, 1.0])
    
    mean_err = []
    for i in range(4):
        mask = (sigma_flat >= quantiles[i]) & (sigma_flat < quantiles[i+1])
        mean_err.append(error_flat[mask].mean())
    
    plt.figure(figsize=(6,4))
    plt.bar(
        ["Q1 (low σ)", "Q2", "Q3", "Q4 (high σ)"],
        mean_err
    )
    plt.ylabel("Mean Absolute Error")
    plt.title("Prediction Error vs Uncertainty Quantile")
    plt.tight_layout()
    plt.savefig(f"{path}/sigma_quantile_error_seed{seed}.png", dpi=300)
    plt.close()
