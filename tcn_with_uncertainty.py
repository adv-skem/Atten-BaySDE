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
path = "./01_TCN_REST1_with_uncertainty"
os.makedirs(path, exist_ok=True)

H = 8
num_epochs = 800
batch_size = 80
num_channels = [64, 64]
kernel_size = 3

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.set_default_dtype(torch.float32)
print("Using device:", device)

# ======================================================
# 读取数据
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

# ======================================================
# 标准化（训练段）
# ======================================================
i_tc_T = i_tc.T
train_T = int(0.8 * i_tc_T.shape[0])

scaler = StandardScaler()
scaler.fit(i_tc_T[:train_T])
i_tc_T = scaler.transform(i_tc_T)
i_tc = i_tc_T.T.astype(np.float32)

# ======================================================
# 构造滑动窗口
# ======================================================
inputs = torch.from_numpy(
    np.stack([i_tc[:, t:t+H] for t in range(T - H)])
).float()

targets = torch.from_numpy(
    np.stack([i_tc[:, t+H] for t in range(T - H)])
).float().unsqueeze(-1)

total = inputs.shape[0]
train_size = int(total * 0.8)

inputs_train = inputs[:train_size]
targets_train = targets[:train_size]
inputs_test = inputs[train_size:]
targets_test = targets[train_size:]

train_loader = DataLoader(
    TensorDataset(inputs_train, targets_train),
    batch_size=batch_size, shuffle=True
)
test_loader = DataLoader(
    TensorDataset(inputs_test, targets_test),
    batch_size=batch_size, shuffle=False
)

# ======================================================
# TCN 模块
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

        self.conv1 = nn.Conv1d(in_ch, out_ch, kernel_size,
                               padding=padding, dilation=dilation)
        self.chomp1 = Chomp1d(padding)
        self.relu1 = nn.ReLU()

        self.conv2 = nn.Conv1d(out_ch, out_ch, kernel_size,
                               padding=padding, dilation=dilation)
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


class TCN_Uncertainty(nn.Module):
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

        self.mu_head = nn.Linear(num_channels[-1], 1)
        self.sigma_head = nn.Sequential(
            nn.Linear(num_channels[-1], 1),
            nn.Softplus()
        )

    def forward(self, x):
        # x: (B, nvar, H)
        B, N, H = x.shape
        x = x.reshape(B * N, 1, H)

        y = self.network(x)
        h = y[:, :, -1]

        mu = self.mu_head(h)
        sigma = self.sigma_head(h) + 1e-4

        mu = mu.reshape(B, N, 1)
        sigma = sigma.reshape(B, N, 1)
        return mu, sigma


# ======================================================
# Gaussian NLL
# ======================================================
def gaussian_nll(y, mu, sigma):
    var = sigma ** 2
    return 0.5 * ((y - mu) ** 2 / var + torch.log(var)).mean()


model = TCN_Uncertainty(num_channels, kernel_size).to(device)
optimizer = optim.Adam(model.parameters(), lr=1e-3)

# ======================================================
# 训练 / 测试
# ======================================================
def train_epoch(loader):
    model.train()
    losses = []
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        mu, sigma = model(x)
        loss = gaussian_nll(y, mu, sigma)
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
            mu, sigma = model(x)
            losses.append(gaussian_nll(y, mu, sigma).item())
    return np.mean(losses)


train_losses, test_losses = [], []
for epoch in tqdm(range(num_epochs), desc="Training TCN + Uncertainty"):
    train_losses.append(train_epoch(train_loader))
    test_losses.append(eval_epoch(test_loader))

# ======================================================
# 推断 & 统计
# ======================================================
with torch.no_grad():
    mu_test, sigma_test = model(inputs_test.to(device))

mu_test = mu_test.cpu().numpy()[:, :, 0]
sigma_test = sigma_test.cpu().numpy()[:, :, 0]
y_true = targets_test.numpy()[:, :, 0]

print("TCN R2 score:", r2_score(y_true, mu_test))

np.save(f"{path}/mean_pred.npy", mu_test)
np.save(f"{path}/sigma_pred.npy", sigma_test)

# ======================================================
# σ 时间序列
# ======================================================
roi = 0
T_plot = 400

plt.figure(figsize=(10,4))
plt.plot(sigma_test[-T_plot:, roi])
plt.xlabel("Time")
plt.ylabel("σ")
plt.title(f"TCN Predictive Uncertainty over Time (ROI {roi+1})")
plt.tight_layout()
plt.savefig(f"{path}/sigma_timeseries_ROI{roi+1}.png", dpi=300)
plt.close()

# ======================================================
# σ 分布
# ======================================================
plt.figure(figsize=(6,4))
plt.hist(sigma_test.reshape(-1), bins=50, density=True)
plt.xlabel("σ")
plt.ylabel("Density")
plt.title("Distribution of Predictive Uncertainty (TCN)")
plt.tight_layout()
plt.savefig(f"{path}/sigma_distribution.png", dpi=300)
plt.close()

# ======================================================
# σ vs |error|
# ======================================================
abs_error = np.abs(mu_test - y_true)

plt.figure(figsize=(5,5))
plt.scatter(
    sigma_test.reshape(-1),
    abs_error.reshape(-1),
    s=5, alpha=0.3
)
plt.xlabel("Predicted σ")
plt.ylabel("|Prediction Error|")
plt.title("TCN: Predictive Uncertainty vs Error")
plt.tight_layout()
plt.savefig(f"{path}/sigma_vs_error.png", dpi=300)
plt.close()
