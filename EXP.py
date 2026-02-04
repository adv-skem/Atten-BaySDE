import scipy.io
import h5py
import numpy as np
import torch
import os
import matplotlib.pyplot as plt
import pandas as pd
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import r2_score
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm   # 进度条

# ============================================================
# 0) 实验配置：保持与你原脚本一致
# ============================================================
H = 8                 # 滑动窗口长度（不变）
num_epochs = 800      # 不变
batch_size = 80       # 不变
lr = 1e-3             # 不变
seeds = np.arange(1)  # 不变

# 选择模型： "attn" / "exp" / "exp_attn"
model_type = "exp_attn"

# 保存路径（建议按模型分目录，便于对比）
base_path = "./01_lr_Net_lin_REST1_initial_compare"
path = os.path.join(base_path, model_type)
os.makedirs(path, exist_ok=True)

# 数据文件
filepath = "/work/home/scnwxs4bdd/users/shao_yuan/GZX/matfiles1/sub-209228_tc_fc_REST1_r200.mat"

# ============================================================
# 1) 读取数据（不变）
# ============================================================
try:
    data = scipy.io.loadmat(filepath)
    i_tc = data["i_tc"]
except NotImplementedError:
    with h5py.File(filepath, "r") as f:
        i_tc = f["i_tc"][:]

i_tc = np.array(i_tc, dtype=np.float32)   # (nvar, T)
print("原始 i_tc 范围:", np.min(i_tc), np.max(i_tc))

# ============================================================
# 2) 标准化（不变：仅用训练段拟合）
# ============================================================
i_tc_T = i_tc.T  # (T, nvar)
train_size_time = int(i_tc_T.shape[0] * 0.8)

scaler = StandardScaler()
scaler.fit(i_tc_T[:train_size_time])

i_tc_T = scaler.transform(i_tc_T)
i_tc = i_tc_T.T.astype(np.float32)

print("标准化后 i_tc 范围:", np.min(i_tc), np.max(i_tc))
nvar, T = i_tc.shape

# ============================================================
# 3) 构造滑动窗口输入输出（不变）
# ============================================================
inputs = torch.from_numpy(np.stack([
    i_tc[:, t:t+H] for t in range(T - H)
])).float()   # (samples, nvar, H)

targets = torch.from_numpy(np.stack([
    i_tc[:, t+H] for t in range(T - H)
])).float().unsqueeze(-1)   # (samples, nvar, 1)

print("inputs.shape:", inputs.shape)
print("targets.shape:", targets.shape)

# train/test split（不变）
total = targets.shape[0]
train_size = int(total * 0.8)

inputs_train = inputs[:train_size]
targets_train = targets[:train_size]
inputs_test  = inputs[train_size:]
targets_test = targets[train_size:]

train_dataset = TensorDataset(inputs_train, targets_train)
test_dataset  = TensorDataset(inputs_test, targets_test)

print("train set:", len(train_dataset), "test set:", len(test_dataset))

# ============================================================
# 4) Baseline Attention（原样保留）
# ============================================================
class SingleHeadAttention(nn.Module):
    def __init__(self, nvar, input_dim, emb_dim, use_LN=False, proj_dim=None):
        super(SingleHeadAttention, self).__init__()
        self.input_dim = input_dim
        self.emb_dim = emb_dim
        self.nvar = nvar
        self.use_LN = use_LN
        self.proj_dim = nvar if proj_dim is None else proj_dim

        self.E = nn.Parameter(torch.randn(self.nvar, self.emb_dim))
        self.query_linear = nn.Linear(self.input_dim + self.emb_dim, self.proj_dim, bias=False)
        self.key_linear   = nn.Linear(self.input_dim + self.emb_dim, self.proj_dim, bias=False)
        self.layer_norm1  = nn.LayerNorm(self.input_dim + self.emb_dim)
        self.layer_norm2  = nn.LayerNorm(self.input_dim)

    def forward(self, x):
        # x: (B, nvar, H)
        B, nvar, H = x.size()
        emb = self.E.unsqueeze(0).expand(B, -1, -1)     # (B, nvar, emb_dim)
        x_we = torch.cat((x, emb), dim=-1)              # (B, nvar, H+emb_dim)

        if self.use_LN:
            x_we = self.layer_norm1(x_we)

        Q = self.query_linear(x_we)                     # (B, nvar, proj_dim)
        K = self.key_linear(x_we)                       # (B, nvar, proj_dim)

        attn = torch.matmul(Q, K.transpose(-2, -1))     # (B, nvar, nvar) （未softmax，与原代码一致）

        V = x_we[:, :, :H]                              # (B, nvar, H)
        out = torch.matmul(attn, V) + V                 # (B, nvar, H)

        if self.use_LN:
            out = self.layer_norm2(out)

        pred = out[:, :, -1].unsqueeze(-1)              # (B, nvar, 1)
        return pred, attn


class NetFormer(nn.Module):
    def __init__(self, nvar, input_dim, emb_dim, use_LN=True):
        super(NetFormer, self).__init__()
        self.attention = SingleHeadAttention(nvar, input_dim, emb_dim, use_LN)

    def forward(self, inputs):
        pred, _ = self.attention(inputs)
        return pred

# ============================================================
# 5) 指数积分（Exponential Integrator）编码器
# ============================================================
class ExpIntegratorEncoder(nn.Module):
    """
    对窗口序列 x[:, :, 0:H] 做指数积分型递推编码：
        z_{k+1} = alpha * z_k + (1-alpha) * W x_k
    其中 alpha in (0,1) 可学习 => 稳定指数记忆。
    """
    def __init__(self, nvar, H, d_state=64):
        super().__init__()
        self.nvar = nvar
        self.H = H
        self.d_state = d_state

        # 输入投影：x_k (nvar) -> d_state
        self.in_proj = nn.Linear(nvar, d_state, bias=False)

        # 可学习时间常数参数 -> alpha
        # alpha = sigmoid(alpha_logit) 保证 (0,1)
        self.alpha_logit = nn.Parameter(torch.zeros(d_state))

    def forward(self, x):
        """
        x: (B, nvar, H)
        返回:
          z: (B, d_state)  # 编码后的状态
        """
        B, nvar, H = x.shape
        assert nvar == self.nvar and H == self.H

        # (B, H, nvar)
        x_seq = x.transpose(1, 2)

        # 初值
        z = torch.zeros(B, self.d_state, device=x.device, dtype=x.dtype)

        alpha = torch.sigmoid(self.alpha_logit).unsqueeze(0)  # (1, d_state)
        # 递推编码
        for k in range(H):
            u = self.in_proj(x_seq[:, k, :])                  # (B, d_state)
            z = alpha * z + (1.0 - alpha) * u
        return z


class ExpIntegratorNet(nn.Module):
    """
    纯指数积分编码 + 线性读出
    """
    def __init__(self, nvar, H, d_state=64):
        super().__init__()
        self.enc = ExpIntegratorEncoder(nvar, H, d_state=d_state)
        self.readout = nn.Linear(d_state, nvar, bias=False)

    def forward(self, inputs):
        z = self.enc(inputs)                # (B, d_state)
        y = self.readout(z)                 # (B, nvar)
        return y.unsqueeze(-1)              # (B, nvar, 1)


class ExpIntegratorAttnNet(nn.Module):
    """
    指数积分编码 + ROI attention + 读出
    - 先将窗口编码成每个 ROI 的表示（通过共享编码 + 线性映射到 ROI token）
    - 再做 ROI self-attn（复用你的 SingleHeadAttention 结构，但输入维度改成 token_dim）
    """
    def __init__(self, nvar, H, d_state=64, token_dim=8, use_LN=True):
        super().__init__()
        self.nvar = nvar
        self.H = H

        # 时间编码
        self.enc = ExpIntegratorEncoder(nvar, H, d_state=d_state)

        # 将 global latent -> ROI token 序列 (B, nvar, token_dim)
        self.to_tokens = nn.Linear(d_state, nvar * token_dim, bias=False)
        self.token_dim = token_dim

        # ROI attention：输入当作 (B, nvar, token_dim) 的“窗口”
        self.attn = SingleHeadAttention(nvar, input_dim=token_dim, emb_dim=nvar, use_LN=use_LN)

        # 读出：attn 输出是 (B, nvar, 1)，与 baseline 对齐
        # 这里不额外加 readout，直接用 attn 的最后一维输出作为预测（也可加线性层做微调）

    def forward(self, inputs):
        z = self.enc(inputs)                                  # (B, d_state)
        tokens = self.to_tokens(z).view(-1, self.nvar, self.token_dim)  # (B, nvar, token_dim)

        pred, _ = self.attn(tokens)                           # (B, nvar, 1)
        return pred

    @torch.no_grad()
    def attention(self, inputs):
        # 为了和你保存 attn 的流程一致
        z = self.enc(inputs)
        tokens = self.to_tokens(z).view(-1, self.nvar, self.token_dim)
        pred, attn = self.attn(tokens)
        return pred, attn

# ============================================================
# 6) Train/Eval（不变）
# ============================================================
def train_epoch(dataloader, model, criterion, optimizer, device):
    model.train()
    losses = []
    for xb, yb in dataloader:
        xb = xb.to(device)
        yb = yb.to(device)
        pred = model(xb)
        loss = criterion(pred, yb)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    return float(np.mean(losses))

def eval_epoch(dataloader, model, criterion, device):
    model.eval()
    total_loss = 0.0
    with torch.no_grad():
        for xb, yb in dataloader:
            xb = xb.to(device)
            yb = yb.to(device)
            pred = model(xb)
            total_loss += criterion(pred, yb).item()
    return total_loss / len(dataloader)

# ============================================================
# 7) 训练主程序（不变的超参、不变的保存逻辑）
# ============================================================
torch.set_default_dtype(torch.float32)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

emb_dim = nvar
input_dim = H

for seed in seeds:
    print("seed", seed)
    torch.manual_seed(int(seed))
    np.random.seed(int(seed))

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader  = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    # 选模型（对比开关）
    if model_type == "attn":
        model = NetFormer(nvar, input_dim, emb_dim, use_LN=True).to(device)
    elif model_type == "exp":
        model = ExpIntegratorNet(nvar, H, d_state=64).to(device)
    elif model_type == "exp_attn":
        model = ExpIntegratorAttnNet(nvar, H, d_state=64, token_dim=8, use_LN=True).to(device)
    else:
        raise ValueError("model_type must be one of: attn / exp / exp_attn")

    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)

    train_losses, test_losses = [], []

    for epoch in tqdm(range(num_epochs), desc=f"Training {model_type} seed {seed}"):
        tr = train_epoch(train_loader, model, criterion, optimizer, device)
        te = eval_epoch(test_loader, model, criterion, device)
        train_losses.append(tr)
        test_losses.append(te)

    # ==== 保存 loss 曲线 ====
    plt.semilogy(train_losses, label="train")
    plt.semilogy(test_losses, label="test")
    plt.xlabel("# epochs")
    plt.ylabel("loss")
    plt.title(f"{model_type} | seed {seed}")
    plt.legend()
    plt.savefig(f"{path}/REST1_loss_curve_seed{seed}.png", dpi=300, bbox_inches="tight")
    plt.close()

    # ==== 保存 Excel ====
    df_losses = pd.DataFrame({"train_loss": train_losses, "test_loss": test_losses})
    df_losses.to_excel(f"{path}/REST1_losses_seed{seed}.xlsx", index_label="epoch")

    # ==== 保存预测结果 ====
    with torch.no_grad():
        # 为了兼容保存 attention：只有含 attention 的模型才输出 attn
        if model_type == "attn":
            test_pred, test_attn = model.attention(inputs_test.to(device))
        elif model_type == "exp_attn":
            test_pred, test_attn = model.attention(inputs_test.to(device))
        else:
            test_pred = model(inputs_test.to(device))
            test_attn = None

        test_pred_np = test_pred.cpu().numpy()
        np.save(f"{path}/REST1_pred_seed{seed}.npy", test_pred_np)

        r2 = r2_score(targets_test.numpy()[:, :, 0], test_pred_np[:, :, 0])
        print("R2 score:", r2)

        if test_attn is not None:
            test_attn_np = test_attn.cpu().numpy()
            np.save(f"{path}/REST1_attn_seed{seed}.npy", test_attn_np)

            # 保存前10个注意力矩阵
            num_to_save = min(10, test_attn_np.shape[0])
            np.savez(f"{path}/REST1_attn_first10_seed{seed}.npz", attn=test_attn_np[:num_to_save])

            # 平均注意力热力图
            avg_attn = np.mean(test_attn_np, axis=0)
            plt.figure(figsize=(8, 6))
            vmax = np.max(np.abs(avg_attn))
            im = plt.imshow(avg_attn, cmap="seismic", vmin=-vmax, vmax=vmax)
            plt.colorbar(im, fraction=0.046, pad=0.04)
            plt.title(f"Average Attention Heatmap ({model_type}) seed {seed}", fontsize=14)
            plt.xlabel("Key variables", fontsize=12)
            plt.ylabel("Query variables", fontsize=12)

            step = max(1, nvar // 10)
            plt.xticks(np.arange(0, nvar, step), np.arange(1, nvar + 1, step), rotation=45, fontsize=8)
            plt.yticks(np.arange(0, nvar, step), np.arange(1, nvar + 1, step), fontsize=8)

            for i in range(nvar):
                plt.fill_between([i - 0.5, i + 0.5], i - 0.5, i + 0.5, color="lightgrey")

            plt.tight_layout()
            plt.savefig(f"{path}/REST1_attn_heatmap_seed{seed}.png", dpi=300, bbox_inches="tight")
            plt.close()

            # 单样本注意力热图
            sample_idx = 0
            sample_attn = test_attn_np[sample_idx]
            plt.figure(figsize=(7, 6))
            vmax = np.max(np.abs(sample_attn))
            im = plt.imshow(sample_attn, cmap="seismic", vmin=-vmax, vmax=vmax)
            plt.colorbar(im, fraction=0.046, pad=0.04)
            plt.title(f"Attention Heatmap Sample {sample_idx} ({model_type}) seed {seed}", fontsize=14)
            plt.xlabel("Key variables", fontsize=12)
            plt.ylabel("Query variables", fontsize=12)

            step = max(1, nvar // 10)
            plt.xticks(np.arange(0, nvar, step), np.arange(1, nvar + 1, step), rotation=45, fontsize=8)
            plt.yticks(np.arange(0, nvar, step), np.arange(1, nvar + 1, step), fontsize=8)

            for i in range(nvar):
                plt.fill_between([i - 0.5, i + 0.5], i - 0.5, i + 0.5, color="lightgrey")

            plt.tight_layout()
            plt.savefig(f"{path}/REST1_attn_heatmap_sample{sample_idx}_seed{seed}.png", dpi=300, bbox_inches="tight")
            plt.close()

        # ==== 时间序列预测 vs 真实值（与你原逻辑一致）====
        y_true = targets_test.cpu().numpy()[:, :, 0]
        y_pred = test_pred_np[:, :, 0]

        roi_idx = 0
        plt.figure(figsize=(10, 4))
        plt.plot(y_true[-400:, roi_idx], label="Ground Truth")
        plt.plot(y_pred[-400:, roi_idx], label="Prediction", linestyle="--")
        plt.title(f"{model_type} | ROI {roi_idx+1} | seed {seed}")
        plt.legend()
        plt.tight_layout()
        plt.savefig(f"{path}/REST1_timeseries_ROI{roi_idx+1}_seed{seed}.png", dpi=300, bbox_inches="tight")
        plt.close()

        roi_list = [0, 1, 2, 3]
        plt.figure(figsize=(10, 2.5 * len(roi_list)))
        for i, roi_idx in enumerate(roi_list):
            plt.subplot(len(roi_list), 1, i + 1)
            plt.plot(y_true[-400:, roi_idx], label="GT")
            plt.plot(y_pred[-400:, roi_idx], label="Pred", linestyle="--")
            plt.ylabel(f"ROI {roi_idx+1}")
            if i == 0:
                plt.title(f"Prediction vs GT ({model_type}) seed {seed}")
                plt.legend()
            if i == len(roi_list) - 1:
                plt.xlabel("Time index (last 400 steps)")
        plt.tight_layout()
        plt.savefig(f"{path}/REST1_timeseries_multiROI_seed{seed}.png", dpi=300, bbox_inches="tight")
        plt.close()

print("Done.")
