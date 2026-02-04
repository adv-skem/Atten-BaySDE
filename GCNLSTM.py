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
from tqdm import tqdm

# ======================================================
# 基本设置
# ======================================================
path = "./01_GCN_LSTM_REST1"
os.makedirs(path, exist_ok=True)

H = 8
num_epochs = 800
batch_size = 80
gcn_hidden = 32
lstm_hidden = 64

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.set_default_dtype(torch.float32)
print("Using device:", device)

# ======================================================
# 读取 .mat 文件
# ======================================================
filepath = "/work/home/scnwxs4bdd/users/shao_yuan/GZX/matfiles1/sub-209228_tc_fc_REST1_r200.mat"

try:
    data = scipy.io.loadmat(filepath)
    i_tc = data["i_tc"]
except NotImplementedError:
    with h5py.File(filepath, "r") as f:
        i_tc = f["i_tc"][:]

i_tc = np.array(i_tc, dtype=np.float32)
nvar, T = i_tc.shape
print("Raw range:", i_tc.min(), i_tc.max())

# ======================================================
# StandardScaler（仅训练段）
# ======================================================
i_tc_T = i_tc.T
train_T = int(i_tc_T.shape[0] * 0.8)

scaler = StandardScaler()
scaler.fit(i_tc_T[:train_T])
i_tc_T = scaler.transform(i_tc_T)
i_tc = i_tc_T.T.astype(np.float32)

print("Standardized range:", i_tc.min(), i_tc.max())

# ======================================================
# 构造 FC 邻接矩阵（基于训练段）
# ======================================================
fc = np.corrcoef(i_tc[:, :train_T])
fc = np.nan_to_num(fc)
fc = np.clip(fc, -0.99, 0.99)

# 归一化邻接矩阵
A = torch.from_numpy(fc).float()
A = A + torch.eye(nvar)

deg = torch.sum(A, dim=1)
deg = torch.clamp(deg, min=1e-6)   # 防止除零 / inf
D = torch.diag(deg ** -0.5)

A_norm = D @ A @ D
A_norm = A_norm.to(device)

# ======================================================
# 构造滑动窗口
# ======================================================
inputs = torch.from_numpy(
    np.stack([i_tc[:, t:t+H] for t in range(T - H)])
).float()                     # (samples, nvar, H)

targets = torch.from_numpy(
    np.stack([i_tc[:, t+H] for t in range(T - H)])
).float().unsqueeze(-1)       # (samples, nvar, 1)

total = inputs.shape[0]
train_size = int(total * 0.8)

inputs_train = inputs[:train_size]
targets_train = targets[:train_size]
inputs_test = inputs[train_size:]
targets_test = targets[train_size:]

train_loader = DataLoader(
    TensorDataset(inputs_train, targets_train),
    batch_size=batch_size,
    shuffle=True
)
test_loader = DataLoader(
    TensorDataset(inputs_test, targets_test),
    batch_size=batch_size,
    shuffle=False
)

print("Train:", len(inputs_train), "Test:", len(inputs_test))

# ======================================================
# GCN + LSTM 模型
# ======================================================
class GCNLayer(nn.Module):
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.linear = nn.Linear(in_dim, out_dim)

    def forward(self, x, A):
        # x: (B, nvar, in_dim)
        return self.linear(torch.matmul(A, x))


class GCN_LSTM(nn.Module):
    def __init__(self):
        super().__init__()
        self.gcn = GCNLayer(1, gcn_hidden)
        self.lstm = nn.LSTM(
            input_size=gcn_hidden,
            hidden_size=lstm_hidden,
            num_layers=1,
            batch_first=True
        )
        self.fc = nn.Linear(lstm_hidden, 1)

    def forward(self, x):
        # x: (B, nvar, H)
        B, N, H = x.shape

        # GCN at each time step
        gcn_out = []
        for t in range(H):
            xt = x[:, :, t].unsqueeze(-1)          # (B, nvar, 1)
            gcn_out.append(self.gcn(xt, A_norm))   # (B, nvar, gcn_hidden)

        gcn_out = torch.stack(gcn_out, dim=2)      # (B, nvar, H, gcn_hidden)

        # reshape for LSTM: (B*N, H, gcn_hidden)
        gcn_out = gcn_out.reshape(B * N, H, gcn_hidden)

        lstm_out, _ = self.lstm(gcn_out)
        out = self.fc(lstm_out[:, -1, :])          # (B*N, 1)

        return out.reshape(B, N, 1)


model = GCN_LSTM().to(device)
criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=1e-3)

# ======================================================
# 训练 / 测试
# ======================================================
def train_epoch(loader):
    model.train()
    losses = []
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        pred = model(x)
        loss = criterion(pred, y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    return np.mean(losses)

def eval_epoch(loader):
    model.eval()
    losses = []
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            losses.append(criterion(model(x), y).item())
    return np.mean(losses)

train_losses, test_losses = [], []

for epoch in tqdm(range(num_epochs), desc="Training GCN+LSTM"):
    train_losses.append(train_epoch(train_loader))
    test_losses.append(eval_epoch(test_loader))

# ======================================================
# Loss 曲线
# ======================================================
plt.semilogy(train_losses, label="train")
plt.semilogy(test_losses, label="test")
plt.legend()
plt.tight_layout()
plt.savefig(f"{path}/loss_curve.png", dpi=300)
plt.close()

# ======================================================
# 测试预测 & R²
# ======================================================
with torch.no_grad():
    test_pred = model(inputs_test.to(device)).cpu().numpy()

y_true = targets_test.numpy()[:, :, 0]
y_pred = test_pred[:, :, 0]

print("R2 score:", r2_score(y_true, y_pred))

# ======================================================
# 时间序列对比（后 400 步）
# ======================================================
roi_list = [0, 1, 2, 3]

plt.figure(figsize=(10, 2.5 * len(roi_list)))
for i, roi in enumerate(roi_list):
    plt.subplot(len(roi_list), 1, i + 1)
    plt.plot(y_true[-400:, roi], label="GT")
    plt.plot(y_pred[-400:, roi], label="Pred", linestyle="--")
    plt.ylabel(f"ROI {roi+1}")
    if i == 0:
        plt.title("GCN + LSTM Prediction (last 400 steps)")
        plt.legend()
    if i == len(roi_list) - 1:
        plt.xlabel("Time index")

plt.tight_layout()
plt.savefig(f"{path}/timeseries_last400.png", dpi=300)
plt.close()
