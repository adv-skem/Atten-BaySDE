"""
LSTM + Aleatoric & Epistemic Uncertainty (Single-file, Deep Ensemble)

- Aleatoric: heteroscedastic Gaussian (sigma head)
- Epistemic: Deep Ensemble (multiple LSTMs with different seeds)
- Variance decomposition via law of total variance

Outputs:
  - mean_pred.npy
  - std_alea.npy
  - std_epi.npy
  - std_total.npy
"""

import os
import h5py
import scipy.io
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt

from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score
from tqdm import tqdm

# ======================================================
# Basic settings
# ======================================================
path = "./LSTM_Ensemble_Epi_Ale"
os.makedirs(path, exist_ok=True)

H = 8
hidden_dim = 64
num_epochs = 800
batch_size = 80
lr = 1e-3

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

i_tc = np.array(i_tc, dtype=np.float32)  # (nvar, T)
nvar, T = i_tc.shape

# ======================================================
# Standardization (train segment only)
# ======================================================
i_tc_T = i_tc.T
train_T = int(0.8 * i_tc_T.shape[0])
print("Training time steps:", train_T)
scaler = StandardScaler()
scaler.fit(i_tc_T[:train_T])
i_tc_T = scaler.transform(i_tc_T)
i_tc = i_tc_T.T.astype(np.float32)

# ======================================================
# Sliding windows
# ======================================================
inputs = torch.from_numpy(
    np.stack([i_tc[:, t:t+H] for t in range(T - H)])
).float()  # (N, nvar, H)

targets = torch.from_numpy(
    np.stack([i_tc[:, t+H] for t in range(T - H)])
).float().unsqueeze(-1)  # (N, nvar, 1)

N = inputs.shape[0]
train_N = int(0.8 * N)

train_dataset = TensorDataset(inputs[:train_N], targets[:train_N])
test_dataset = TensorDataset(inputs[train_N:], targets[train_N:])

train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

# ======================================================
# LSTM with mean & aleatoric variance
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
        self.mu_head = nn.Linear(hidden_dim, 1)
        self.sigma_head = nn.Sequential(
            nn.Linear(hidden_dim, 1),
            nn.Softplus()
        )

    def forward(self, x):
        # x: (B, nvar, H)
        B, N, H = x.shape
        x = x.reshape(B * N, H, 1)

        out, _ = self.lstm(x)
        h_last = out[:, -1, :]

        mu = self.mu_head(h_last)
        sigma = self.sigma_head(h_last) + 1e-4

        mu = mu.reshape(B, N, 1)
        sigma = sigma.reshape(B, N, 1)
        return mu, sigma

# ======================================================
# Gaussian NLL (aleatoric)
# ======================================================
def gaussian_nll(y, mu, sigma):
    var = sigma ** 2
    return 0.5 * ((y - mu) ** 2 / var + torch.log(var)).mean()

# ======================================================
# Train / Eval functions
# ======================================================
def train_epoch(model, loader, optimizer):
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

def eval_epoch(model, loader):
    model.eval()
    losses = []
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            mu, sigma = model(x)
            losses.append(gaussian_nll(y, mu, sigma).item())
    return np.mean(losses)

# ======================================================
# Train ensemble
# ======================================================
models = []

for k, seed in enumerate(seeds):
    print(f"Training ensemble member {k+1}/{ensemble_size} | seed={seed}")
    torch.manual_seed(int(seed))
    np.random.seed(int(seed))

    model = LSTMForecaster(hidden_dim).to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr)

    for epoch in tqdm(range(num_epochs), desc=f"LSTM ensemble {k}"):
        train_epoch(model, train_loader, optimizer)
        eval_epoch(model, test_loader)

    models.append(model)

# ======================================================
# Ensemble prediction & variance decomposition
# ======================================================
@torch.no_grad()
def predict_ensemble(models, x):
    mus = []
    vars_alea = []

    for m in models:
        mu, sigma = m(x.to(device))
        mu = mu.cpu().numpy()[:, :, 0]
        var = (sigma.cpu().numpy()[:, :, 0]) ** 2

        mus.append(mu)
        vars_alea.append(var)

    mus = np.stack(mus, axis=0)         # (K, N, nvar)
    vars_alea = np.stack(vars_alea, axis=0)

    mean_pred = mus.mean(axis=0)

    var_epi = mus.var(axis=0)            # epistemic
    var_alea = vars_alea.mean(axis=0)    # aleatoric
    var_total = var_epi + var_alea

    return (
        mean_pred,
        np.sqrt(var_alea),
        np.sqrt(var_epi),
        np.sqrt(var_total)
    )

# ======================================================
# Inference
# ======================================================
x_test = inputs[train_N:]
y_test = targets[train_N:].numpy()[:, :, 0]

mean_pred, std_alea, std_epi, std_total = predict_ensemble(models, x_test)

print("R2 (ensemble mean):", r2_score(y_test, mean_pred))

np.save(f"{path}/mean_pred.npy", mean_pred)
np.save(f"{path}/std_alea.npy", std_alea)
np.save(f"{path}/std_epi.npy", std_epi)
np.save(f"{path}/std_total.npy", std_total)



# ======================================================
# Histogram: Aleatoric & Epistemic uncertainty distributions
# ======================================================
T_tail = 400  # number of last time steps

std_alea_tail = std_alea[-T_tail:, :]
std_epi_tail = std_epi[-T_tail:, :]
std_total_tail = std_total[-T_tail:, :]
# flatten all time × ROI points
std_alea_flat = std_alea.reshape(-1)
std_epi_flat = std_epi.reshape(-1)
std_total_flat = std_total.reshape(-1)

# ----------------------
# Aleatoric histogram
# ----------------------
plt.figure(figsize=(6,4))
plt.hist(std_alea_flat, bins=100, density=True)
plt.xlabel("Aleatoric std")
plt.ylabel("Density")
plt.title("Distribution of Aleatoric Uncertainty (LSTM Ensemble)")
plt.tight_layout()
plt.savefig(f"{path}/hist_aleatoric_std.png", dpi=300)
plt.close()

# ----------------------
# Epistemic histogram
# ----------------------
plt.figure(figsize=(6,4))
plt.hist(std_epi_flat, bins=100, density=True)
plt.xlabel("Epistemic std")
plt.ylabel("Density")
plt.title("Distribution of Epistemic Uncertainty (LSTM Ensemble)")
plt.tight_layout()
plt.savefig(f"{path}/hist_epistemic_std.png", dpi=300)
plt.close()

# ----------------------
# Overlay: Aleatoric vs Epistemic
# ----------------------
plt.figure(figsize=(6,4))
plt.hist(std_alea_flat, bins=100, density=True, alpha=0.6, label="Aleatoric")
plt.hist(std_epi_flat, bins=100, density=True, alpha=0.6, label="Epistemic")
plt.xlabel("Predicted std")
plt.ylabel("Density")
plt.title("Aleatoric vs Epistemic Uncertainty (LSTM Ensemble)")
plt.legend()
plt.tight_layout()
plt.savefig(f"{path}/hist_alea_epi_overlay.png", dpi=300)
plt.close()

# ----------------------
# Overlay (log-scale, recommended)
# ----------------------
plt.figure(figsize=(6,4))
plt.hist(std_alea_flat, bins=100, density=True, alpha=0.6, label="Aleatoric")
plt.hist(std_epi_flat, bins=100, density=True, alpha=0.6, label="Epistemic")
plt.xscale("log")
plt.xlabel("Predicted std (log scale)")
plt.ylabel("Density")
plt.title("Aleatoric vs Epistemic Uncertainty (Log Scale)")
plt.legend()
plt.tight_layout()
plt.savefig(f"{path}/hist_alea_epi_overlay_log.png", dpi=300)
plt.close()

# ======================================================
# Visualization examples
# ======================================================
roi = 0
T_plot = 400
t = np.arange(T_plot)

plt.figure(figsize=(11,4))
plt.plot(y_test[-T_plot:, roi], label="GT")
plt.plot(mean_pred[-T_plot:, roi], "--", label="Ensemble Mean")
plt.fill_between(
    t,
    mean_pred[-T_plot:, roi] - 2*std_total[-T_plot:, roi],
    mean_pred[-T_plot:, roi] + 2*std_total[-T_plot:, roi],
    alpha=0.3, label="±2 std (total)"
)
plt.legend()
plt.title(f"LSTM Ensemble Prediction + Uncertainty | ROI {roi+1}")
plt.tight_layout()
plt.savefig(f"{path}/timeseries_uncertainty_ROI{roi+1}.png", dpi=300)
plt.close()

print("Done.")
