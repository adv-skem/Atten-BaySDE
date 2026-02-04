"""
TCN + Aleatoric & Epistemic Uncertainty (Single-file, Deep Ensemble)

- Aleatoric: heteroscedastic Gaussian (sigma head)
- Epistemic: Deep Ensemble (multiple TCNs with different seeds)
- Variance decomposition via law of total variance
"""

import os
import h5py
import scipy.io
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
import pandas as pd

from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score
from tqdm import tqdm

# ======================================================
# Basic settings
# ======================================================
path = "./TCN_Ensemble_Epi_Ale"
os.makedirs(path, exist_ok=True)

H = 8
num_epochs = 800
batch_size = 80
num_channels = [64, 64]
kernel_size = 3

ensemble_size = 5
seeds = np.arange(ensemble_size)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.set_default_dtype(torch.float32)
print("Using device:", device)

# ======================================================
# Load data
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
# Standardization (train only)
# ======================================================
i_tc_T = i_tc.T
train_T = int(0.8 * i_tc_T.shape[0])

scaler = StandardScaler()
scaler.fit(i_tc_T[:train_T])
i_tc_T = scaler.transform(i_tc_T)
i_tc = i_tc_T.T.astype(np.float32)

# ======================================================
# Sliding windows
# ======================================================
inputs = torch.from_numpy(
    np.stack([i_tc[:, t:t+H] for t in range(T - H)])
).float()

targets = torch.from_numpy(
    np.stack([i_tc[:, t+H] for t in range(T - H)])
).float().unsqueeze(-1)

N = inputs.shape[0]
train_N = int(0.8 * N)

train_loader = DataLoader(
    TensorDataset(inputs[:train_N], targets[:train_N]),
    batch_size=batch_size, shuffle=True
)
test_loader = DataLoader(
    TensorDataset(inputs[train_N:], targets[train_N:]),
    batch_size=batch_size, shuffle=False
)

# ======================================================
# TCN blocks
# ======================================================
class Chomp1d(nn.Module):
    def __init__(self, chomp):
        super().__init__()
        self.chomp = chomp
    def forward(self, x):
        return x[:, :, :-self.chomp]

class TemporalBlock(nn.Module):
    def __init__(self, in_ch, out_ch, kernel, dilation):
        super().__init__()
        padding = (kernel - 1) * dilation
        self.conv1 = nn.Conv1d(in_ch, out_ch, kernel,
                               padding=padding, dilation=dilation)
        self.chomp1 = Chomp1d(padding)
        self.relu1 = nn.ReLU()

        self.conv2 = nn.Conv1d(out_ch, out_ch, kernel,
                               padding=padding, dilation=dilation)
        self.chomp2 = Chomp1d(padding)
        self.relu2 = nn.ReLU()

        self.down = nn.Conv1d(in_ch, out_ch, 1) if in_ch != out_ch else None

    def forward(self, x):
        out = self.relu1(self.chomp1(self.conv1(x)))
        out = self.relu2(self.chomp2(self.conv2(out)))
        res = x if self.down is None else self.down(x)
        return out + res

class TCN_UQ(nn.Module):
    def __init__(self, channels, kernel):
        super().__init__()
        layers = []
        for i in range(len(channels)):
            layers.append(
                TemporalBlock(
                    1 if i == 0 else channels[i-1],
                    channels[i],
                    kernel,
                    dilation=2**i
                )
            )
        self.net = nn.Sequential(*layers)
        self.mu_head = nn.Linear(channels[-1], 1)
        self.sigma_head = nn.Sequential(
            nn.Linear(channels[-1], 1),
            nn.Softplus()
        )

    def forward(self, x):
        B, N, H = x.shape
        x = x.reshape(B*N, 1, H)
        y = self.net(x)[:, :, -1]
        mu = self.mu_head(y)
        sigma = self.sigma_head(y) + 1e-4
        return mu.reshape(B, N, 1), sigma.reshape(B, N, 1)

# ======================================================
# Gaussian NLL
# ======================================================
def gaussian_nll(y, mu, sigma):
    var = sigma**2
    return 0.5 * ((y-mu)**2/var + torch.log(var)).mean()

# ======================================================
# Train ensemble
# ======================================================
models = []

for k, seed in enumerate(seeds):
    print(f"Training TCN ensemble {k+1}/{ensemble_size}")
    torch.manual_seed(int(seed))
    np.random.seed(int(seed))

    model = TCN_UQ(num_channels, kernel_size).to(device)
    optimizer = optim.Adam(model.parameters(), lr=1e-3)

    for _ in tqdm(range(num_epochs), desc=f"TCN member {k}"):
        model.train()
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            mu, sigma = model(x)
            loss = gaussian_nll(y, mu, sigma)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

    models.append(model)

# ======================================================
# Ensemble inference + variance decomposition
# ======================================================
@torch.no_grad()
def predict_ensemble(models, x):
    mus, vars_alea = [], []
    for m in models:
        mu, sigma = m(x.to(device))
        mus.append(mu.cpu().numpy()[:, :, 0])
        vars_alea.append((sigma.cpu().numpy()[:, :, 0])**2)

    mus = np.stack(mus)
    vars_alea = np.stack(vars_alea)

    mean = mus.mean(axis=0)
    var_epi = mus.var(axis=0)
    var_alea = vars_alea.mean(axis=0)
    return mean, np.sqrt(var_alea), np.sqrt(var_epi), np.sqrt(var_alea+var_epi)

# ======================================================
# Inference
# ======================================================
x_test = inputs[train_N:]
y_test = targets[train_N:].numpy()[:, :, 0]

mean_pred, std_alea, std_epi, std_total = predict_ensemble(models, x_test)

print("R2 (ensemble mean):", r2_score(y_test, mean_pred))

# ======================================================
# Visualization: last 400 time steps
# ======================================================
T_tail = 400

std_alea_flat = std_alea[-T_tail:].reshape(-1)
std_epi_flat = std_epi[-T_tail:].reshape(-1)

plt.figure(figsize=(6,4))
plt.hist(std_alea_flat, bins=100, density=True, alpha=0.6, label="Aleatoric")
plt.hist(std_epi_flat, bins=100, density=True, alpha=0.6, label="Epistemic")
plt.xscale("log")
plt.xlabel("Predicted std (log)")
plt.ylabel("Density")
plt.title("TCN Uncertainty Distribution (last 400 steps)")
plt.legend()
plt.tight_layout()
plt.savefig(f"{path}/hist_alea_epi_last400.png", dpi=300)
plt.close()

print("Done.")
