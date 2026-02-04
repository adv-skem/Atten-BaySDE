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
path = "./01_TCN_REST1"
os.makedirs(path, exist_ok=True)

H = 8
num_epochs = 800
batch_size = 80
num_channels = [64, 64]   # TCN 隐层通道
kernel_size = 3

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

i_tc = np.array(i_tc, dtype=np.float32)   # (nvar, T)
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
# 构造滑动窗口
# ======================================================
inputs = torch.from_numpy(
    np.stack([i_tc[:, t:t+H] for t in range(T - H)])
).float()                      # (samples, nvar, H)

targets = torch.from_numpy(
    np.stack([i_tc[:, t+H] for t in range(T - H)])
).float().unsqueeze(-1)        # (samples, nvar, 1)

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
# TCN 组件
# ======================================================
class Chomp1d(nn.Module):
    def __init__(self, chomp_size):
        super().__init__()
        self.chomp_size = chomp_size

    def forward(self, x):
        return x[:, :, :-self.chomp_size]


class TemporalBlock(nn.Module):
    def __init__(self, in_ch, out_ch, kernel_size, dilation):
        super().__init__()
        padding = (kernel_size - 1) * dilation

        self.conv1 = nn.Conv1d(
            in_ch, out_ch, kernel_size,
            padding=padding, dilation=dilation
        )
        self.chomp1 = Chomp1d(padding)
        self.relu1 = nn.ReLU()

        self.conv2 = nn.Conv1d(
            out_ch, out_ch, kernel_size,
            padding=padding, dilation=dilation
        )
        self.chomp2 = Chomp1d(padding)
        self.relu2 = nn.ReLU()

        self.downsample = (
            nn.Conv1d(in_ch, out_ch, 1) if in_ch != out_ch else None
        )

    def forward(self, x):
        out = self.relu1(self.chomp1(self.conv1(x)))
        out = self.relu2(self.chomp2(self.conv2(out)))
        res = x if self.downsample is None else self.downsample(x)
        return out + res


class TCN(nn.Module):
    def __init__(self, num_channels, kernel_size):
        super().__init__()
        layers = []
        for i in range(len(num_channels)):
            dilation = 2 ** i
            in_ch = 1 if i == 0 else num_channels[i - 1]
            out_ch = num_channels[i]
            layers.append(
                TemporalBlock(in_ch, out_ch, kernel_size, dilation)
            )
        self.network = nn.Sequential(*layers)
        self.fc = nn.Linear(num_channels[-1], 1)

    def forward(self, x):
        # x: (B, nvar, H)
        B, N, H = x.shape
        x = x.reshape(B * N, 1, H)      # (B*N, 1, H)
        y = self.network(x)             # (B*N, C, H)
        y = y[:, :, -1]                 # last time step
        y = self.fc(y)                  # (B*N, 1)
        return y.reshape(B, N, 1)


model = TCN(num_channels, kernel_size).to(device)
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

for epoch in tqdm(range(num_epochs), desc="Training TCN"):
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

pd.DataFrame({
    "train_loss": train_losses,
    "test_loss": test_losses
}).to_excel(f"{path}/losses.xlsx", index_label="epoch")

# ======================================================
# 测试预测 & R²
# ======================================================
with torch.no_grad():
    test_pred = model(inputs_test.to(device)).cpu().numpy()

y_true = targets_test.numpy()[:, :, 0]
y_pred = test_pred[:, :, 0]

print("TCN R2 score:", r2_score(y_true, y_pred))

# ======================================================
# 时间序列对比（后 400 步）
# ======================================================
roi_list = [0, 1, 2, 3]

plt.figure(figsize=(10, 2.5 * len(roi_list)))
for i, roi in enumerate(roi_list):
    plt.subplot(len(roi_list), 1, i + 1)
    plt.plot(y_true[-400:, roi], label="GT")
    plt.plot(y_pred[-400:, roi], label="TCN", linestyle="--")
    plt.ylabel(f"ROI {roi+1}")
    if i == 0:
        plt.title("TCN Prediction vs Ground Truth (last 400 steps)")
        plt.legend()
    if i == len(roi_list) - 1:
        plt.xlabel("Time index")

plt.tight_layout()
plt.savefig(f"{path}/timeseries_last400.png", dpi=300)
plt.close()
