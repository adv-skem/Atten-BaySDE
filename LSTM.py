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
path = "./01_LSTM_REST1"
os.makedirs(path, exist_ok=True)

H = 8            # 滑动窗口长度
num_epochs = 800
batch_size = 80
hidden_dim = 64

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

print("Raw i_tc range:", i_tc.min(), i_tc.max())

# ======================================================
# StandardScaler（仅用训练段拟合）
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

print("inputs:", inputs.shape)
print("targets:", targets.shape)

# ======================================================
# Train / Test split
# ======================================================
total = inputs.shape[0]
train_size = int(total * 0.8)

inputs_train = inputs[:train_size]
targets_train = targets[:train_size]
inputs_test = inputs[train_size:]
targets_test = targets[train_size:]

train_dataset = TensorDataset(inputs_train, targets_train)
test_dataset = TensorDataset(inputs_test, targets_test)

train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

print("Train:", len(train_dataset), "Test:", len(test_dataset))

# ======================================================
# LSTM 模型（共享参数，ROI 独立序列）
# ======================================================
class LSTMForecaster(nn.Module):
    def __init__(self, hidden_dim):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=1,
            hidden_size=hidden_dim,
            num_layers=1,
            batch_first=True
        )
        self.fc = nn.Linear(hidden_dim, 1)

    def forward(self, x):
        # x: (B, nvar, H)
        B, N, H = x.shape
        x = x.reshape(B * N, H, 1)
        out, _ = self.lstm(x)
        out = self.fc(out[:, -1, :])
        return out.reshape(B, N, 1)

model = LSTMForecaster(hidden_dim).to(device)
criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=1e-3)

# ======================================================
# 训练 / 测试函数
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
            pred = model(x)
            losses.append(criterion(pred, y).item())
    return np.mean(losses)

# ======================================================
# 训练
# ======================================================
train_losses, test_losses = [], []

for epoch in tqdm(range(num_epochs), desc="Training LSTM"):
    train_losses.append(train_epoch(train_loader))
    test_losses.append(eval_epoch(test_loader))

# ======================================================
# Loss 曲线
# ======================================================
plt.semilogy(train_losses, label="train")
plt.semilogy(test_losses, label="test")
plt.legend()
plt.xlabel("Epoch")
plt.ylabel("MSE")
plt.tight_layout()
plt.savefig(f"{path}/loss_curve.png", dpi=300)
plt.close()

pd.DataFrame({
    "train_loss": train_losses,
    "test_loss": test_losses
}).to_excel(f"{path}/losses.xlsx", index_label="epoch")

# ======================================================
# 测试预测 + R²
# ======================================================
with torch.no_grad():
    test_pred = model(inputs_test.to(device)).cpu().numpy()

y_true = targets_test.numpy()[:, :, 0]
y_pred = test_pred[:, :, 0]

print("R2 score:", r2_score(y_true, y_pred))

np.save(f"{path}/pred.npy", y_pred)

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
        plt.title("LSTM Prediction vs Ground Truth (last 400 steps)")
        plt.legend()
    if i == len(roi_list) - 1:
        plt.xlabel("Time index")

plt.tight_layout()
plt.savefig(f"{path}/timeseries_last400.png", dpi=300)
plt.close()
