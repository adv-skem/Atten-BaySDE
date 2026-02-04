"""
Variational Bayesian NetFormer-SDE + Deep Ensemble (single-file)

Adds epistemic uncertainty via deep ensembles, while keeping VB noise posterior
(aleatoric uncertainty) per model.

Total predictive variance decomposition:
  Var_total = E_k[ Var_aleatoric_k ] + Var_k[ Mean_k ]

Outputs:
  - mean_pred:      ensemble predictive mean
  - std_alea:       aleatoric std  (sqrt(E_k[ E_q[var] ]))
  - std_epi:        epistemic std  (sqrt(Var_k[mean]))
  - std_total:      total std      (sqrt(std_alea^2 + std_epi^2))
  - attn_mean:      mean attention across ensemble members (optional)

Notes:
- "epistemic" here is ensemble-based (approximate). For full Bayesian weights,
  you'd need variational Bayesian weights / SGLD, etc.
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


# =========================
# Path & Params
# =========================
path = "./04_vb_ensemble_NetFormer_SDE_REST1"
os.makedirs(path, exist_ok=True)

H = 8
num_epochs = 800
batch_size = 80
lr = 1e-3

# Deep Ensemble
ensemble_size = 5
seeds = np.arange(ensemble_size)  # one seed per ensemble member

# Variational / Bayes settings (aleatoric)
beta_kl = 1.0
prior_mu = -2.0
prior_std = 1.0
num_mc_train = 1
num_mc_test = 20
eps_var = 1e-6

# =========================
# Load Data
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
# Standardize on train segment
# =========================
i_tc_T = i_tc.T
train_T = int(0.8 * i_tc_T.shape[0])

scaler = StandardScaler()
scaler.fit(i_tc_T[:train_T])
i_tc_T = scaler.transform(i_tc_T)
i_tc = i_tc_T.T.astype(np.float32)

# =========================
# Sliding windows
# =========================
inputs = torch.from_numpy(
    np.stack([i_tc[:, t:t + H] for t in range(T - H)])
).float()  # (N, nvar, H)

targets = torch.from_numpy(
    np.stack([i_tc[:, t + H] for t in range(T - H)])
).float().unsqueeze(-1)  # (N, nvar, 1)

N = inputs.shape[0]
train_N = int(0.8 * N)

train_dataset = TensorDataset(inputs[:train_N], targets[:train_N])
test_dataset = TensorDataset(inputs[train_N:], targets[train_N:])


# =========================
# Attention (same as yours)
# =========================
class SingleHeadAttention(nn.Module):
    def __init__(self, nvar, input_dim, emb_dim, use_LN=True):
        super().__init__()
        self.nvar = nvar
        self.input_dim = input_dim
        self.emb_dim = emb_dim
        self.use_LN = use_LN

        self.E = nn.Parameter(torch.randn(nvar, emb_dim))
        self.q = nn.Linear(input_dim + emb_dim, nvar, bias=False)
        self.k = nn.Linear(input_dim + emb_dim, nvar, bias=False)
        self.ln1 = nn.LayerNorm(input_dim + emb_dim)
        self.ln2 = nn.LayerNorm(input_dim)

    def forward(self, x):
        B, nvar, H = x.shape
        emb = self.E.unsqueeze(0).expand(B, -1, -1)
        x_cat = torch.cat([x, emb], dim=-1)

        if self.use_LN:
            x_cat = self.ln1(x_cat)

        Q = self.q(x_cat)
        K = self.k(x_cat)

        attn = torch.matmul(Q, K.transpose(-2, -1)) / np.sqrt(nvar)
        attn = torch.softmax(attn, dim=-1)

        values = x_cat[:, :, :H]
        out = torch.matmul(attn, values) + values

        if self.use_LN:
            out = self.ln2(out)

        return out[:, :, -1:].contiguous(), attn


# =========================
# VB NetFormer-SDE (noise only)
# =========================
class NetFormerSDE_VB(nn.Module):
    """
    Outputs:
      mu:          (B, nvar, 1)  mean increment
      logv_mu:     (B, nvar, 1)  posterior mean of log_var
      logv_std:    (B, nvar, 1)  posterior std  of log_var
      attn:        (B, nvar, nvar)
    """
    def __init__(self, nvar, input_dim, emb_dim):
        super().__init__()
        self.attn = SingleHeadAttention(nvar, input_dim, emb_dim)
        self.mu_head = nn.Identity()

        self.logv_mu_head = nn.Linear(1, 1)
        self.logv_rho_head = nn.Linear(1, 1)  # rho -> std via softplus
        self.softplus = nn.Softplus()

    def forward(self, x):
        drift, attn = self.attn(x)           # (B,nvar,1)
        mu = self.mu_head(drift)             # (B,nvar,1)

        logv_mu = self.logv_mu_head(drift)   # (B,nvar,1)
        logv_std = self.softplus(self.logv_rho_head(drift)) + 1e-4

        return mu, logv_mu, logv_std, attn


# =========================
# VB Loss: E_q[NLL] + beta * KL
# =========================
def kl_normal_normal(mu_q, std_q, mu_p, std_p):
    var_q = std_q ** 2
    var_p = std_p ** 2
    return torch.log(std_p / std_q) + (var_q + (mu_q - mu_p) ** 2) / (2.0 * var_p) - 0.5


def vb_gaussian_nll(y, mean, logv_mu, logv_std, beta=1.0, mc_samples=1,
                    prior_mu=-2.0, prior_std=1.0):
    nll_accum = 0.0
    for _ in range(mc_samples):
        eps = torch.randn_like(logv_mu)
        log_var = logv_mu + logv_std * eps
        var = torch.exp(log_var).clamp_min(eps_var)
        nll = 0.5 * (((y - mean) ** 2) / var + torch.log(var))
        nll_accum = nll_accum + nll.mean()

    nll_exp = nll_accum / float(mc_samples)

    mu_p = torch.as_tensor(prior_mu, device=logv_mu.device, dtype=logv_mu.dtype)
    std_p = torch.as_tensor(prior_std, device=logv_mu.device, dtype=logv_mu.dtype)
    kl = kl_normal_normal(logv_mu, logv_std, mu_p, std_p).mean()

    return nll_exp + beta * kl


# =========================
# Train / Eval
# =========================
def train_epoch(loader, model, optimizer, device):
    model.train()
    losses = []
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        x_last = x[:, :, -1:].contiguous()

        mu, logv_mu, logv_std, _ = model(x)
        mean_next = x_last + mu

        loss = vb_gaussian_nll(
            y, mean_next, logv_mu, logv_std,
            beta=beta_kl,
            mc_samples=num_mc_train,
            prior_mu=prior_mu,
            prior_std=prior_std
        )

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    return float(np.mean(losses))


def eval_epoch(loader, model, device):
    model.eval()
    losses = []
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            x_last = x[:, :, -1:].contiguous()

            mu, logv_mu, logv_std, _ = model(x)
            mean_next = x_last + mu

            loss = vb_gaussian_nll(
                y, mean_next, logv_mu, logv_std,
                beta=beta_kl,
                mc_samples=1,
                prior_mu=prior_mu,
                prior_std=prior_std
            )
            losses.append(loss.item())
    return float(np.mean(losses))


# =========================
# Per-model MC prediction (aleatoric only)
# =========================
@torch.no_grad()
def predict_model_mc(model, x, device, mc_samples=20):
    """
    Returns:
      mean_next: (N,nvar) deterministic mean for this model
      var_alea:  (N,nvar) aleatoric variance for this model = E_q[var]
      attn:      (N,nvar,nvar)
    """
    model.eval()
    x = x.to(device)
    x_last = x[:, :, -1:].contiguous()

    mu, logv_mu, logv_std, attn = model(x)
    mean_next = x_last + mu  # (N,nvar,1)

    var_samples = []
    for _ in range(mc_samples):
        eps = torch.randn_like(logv_mu)
        log_var = logv_mu + logv_std * eps
        var = torch.exp(log_var).clamp_min(eps_var)
        var_samples.append(var)

    var_stack = torch.stack(var_samples, dim=0)  # (S,N,nvar,1)
    var_alea = var_stack.mean(dim=0)             # (N,nvar,1) = E_q[var]

    return (
        mean_next.squeeze(-1).cpu().numpy(),
        var_alea.squeeze(-1).cpu().numpy(),
        attn.cpu().numpy()
    )


# =========================
# Ensemble prediction with decomposition
# =========================
def predict_ensemble(models, x, device, mc_samples=20):
    """
    Returns:
      mean_pred: (N,nvar)
      std_alea:  (N,nvar)  sqrt(E_k[ E_q[var_k] ])
      std_epi:   (N,nvar)  sqrt(Var_k[mean_k])
      std_total: (N,nvar)  sqrt(std_alea^2 + std_epi^2)
      attn_mean: (N,nvar,nvar)
    """
    means = []
    vars_alea = []
    attns = []

    for m in models:
        mean_k, var_alea_k, attn_k = predict_model_mc(m, x, device, mc_samples=mc_samples)
        means.append(mean_k)
        vars_alea.append(var_alea_k)
        attns.append(attn_k)

    means = np.stack(means, axis=0)        # (K,N,nvar)
    vars_alea = np.stack(vars_alea, axis=0)  # (K,N,nvar)
    attns = np.stack(attns, axis=0)        # (K,N,nvar,nvar)

    mean_pred = means.mean(axis=0)         # (N,nvar)

    # epistemic variance: Var_k[mean_k]
    var_epi = means.var(axis=0, ddof=0)    # (N,nvar)

    # aleatoric variance: E_k[ E_q[var_k] ]
    var_alea = vars_alea.mean(axis=0)      # (N,nvar)

    var_total = var_alea + var_epi

    std_alea = np.sqrt(np.clip(var_alea, 0.0, None))
    std_epi = np.sqrt(np.clip(var_epi, 0.0, None))
    std_total = np.sqrt(np.clip(var_total, 0.0, None))

    attn_mean = attns.mean(axis=0)

    return mean_pred, std_alea, std_epi, std_total, attn_mean


# =========================
# Main: train K models
# =========================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=batch_size)

models = []
all_train_losses = []
all_test_losses = []

for k, seed in enumerate(seeds):
    torch.manual_seed(int(seed))
    np.random.seed(int(seed))

    print(f"Ensemble member {k+1}/{ensemble_size} | seed={seed}")

    model = NetFormerSDE_VB(nvar, H, nvar).to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr)

    train_losses, test_losses = [], []

    for epoch in tqdm(range(num_epochs), desc=f"train k={k}"):
        train_losses.append(train_epoch(train_loader, model, optimizer, device))
        test_losses.append(eval_epoch(test_loader, model, device))

    models.append(model)
    all_train_losses.append(train_losses)
    all_test_losses.append(test_losses)

    # save each member loss curve
    plt.semilogy(train_losses, label="train")
    plt.semilogy(test_losses, label="test")
    plt.legend()
    plt.title(f"VB NetFormer-SDE member {k} | E[NLL]+beta*KL")
    plt.tight_layout()
    plt.savefig(f"{path}/loss_member{k}_seed{seed}.png", dpi=300)
    plt.close()

# =========================
# Ensemble inference
# =========================
x_test = inputs[train_N:]
y_test = targets[train_N:].cpu().numpy()[:, :, 0]

mean_pred, std_alea, std_epi, std_total, attn_mean = predict_ensemble(
    models, x_test, device, mc_samples=num_mc_test
)

print("R2 (ensemble mean):", r2_score(y_test, mean_pred))

np.save(f"{path}/mean_pred.npy", mean_pred)
np.save(f"{path}/std_alea.npy", std_alea)
np.save(f"{path}/std_epi.npy", std_epi)
np.save(f"{path}/std_total.npy", std_total)
np.save(f"{path}/attn_mean.npy", attn_mean)

# =========================
# Visualization: time series + decomposed uncertainty
# =========================
roi = 0
T_plot = 400
t = np.arange(T_plot)

gt = y_test[-T_plot:, roi]
mu = mean_pred[-T_plot:, roi]
sa = std_alea[-T_plot:, roi]
se = std_epi[-T_plot:, roi]
st = std_total[-T_plot:, roi]

plt.figure(figsize=(11, 4))
plt.plot(gt, label="GT")
plt.plot(mu, "--", label="Ensemble Mean")

plt.fill_between(t, mu - 2*st, mu + 2*st, alpha=0.25, label="±2 std (total)")
plt.fill_between(t, mu - 2*sa, mu + 2*sa, alpha=0.25, label="±2 std (aleatoric)")
plt.fill_between(t, mu - 2*se, mu + 2*se, alpha=0.25, label="±2 std (epistemic)")

plt.legend()
plt.title(f"Prediction + Uncertainty Decomposition | ROI {roi+1}")
plt.tight_layout()
plt.savefig(f"{path}/timeseries_uncertainty_decomp_ROI{roi+1}.png", dpi=300)
plt.close()

# =========================
# Visualization: std time series (aleatoric / epistemic / total)
# =========================
plt.figure(figsize=(11, 4))
plt.plot(sa, label="Aleatoric std")
plt.plot(se, label="Epistemic std")
plt.plot(st, label="Total std")
plt.xlabel("Time")
plt.ylabel("Std")
plt.title(f"Std over Time | ROI {roi+1}")
plt.legend()
plt.tight_layout()
plt.savefig(f"{path}/std_timeseries_decomp_ROI{roi+1}.png", dpi=300)
plt.close()

# =========================
# Diagnostics: uncertainty vs abs error (total + components)
# =========================
abs_error = np.abs(mean_pred - y_test).reshape(-1)
std_total_flat = std_total.reshape(-1)
std_alea_flat = std_alea.reshape(-1)
std_epi_flat = std_epi.reshape(-1)

def scatter_uq(x, y, title, fname):
    plt.figure(figsize=(5, 5))
    plt.scatter(x, y, s=5, alpha=0.25)
    plt.xlabel("Predicted std")
    plt.ylabel("|Prediction Error|")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(fname, dpi=300)
    plt.close()

scatter_uq(std_total_flat, abs_error,
           "Total Uncertainty vs |Error|",
           f"{path}/std_total_vs_error.png")

scatter_uq(std_alea_flat, abs_error,
           "Aleatoric Uncertainty vs |Error|",
           f"{path}/std_alea_vs_error.png")

scatter_uq(std_epi_flat, abs_error,
           "Epistemic Uncertainty vs |Error|",
           f"{path}/std_epi_vs_error.png")

# =========================
# Quantile error analysis (total)
# =========================
q = np.quantile(std_total_flat, [0, 0.25, 0.5, 0.75, 1.0])
mean_err = []
for i in range(4):
    mask = (std_total_flat >= q[i]) & (std_total_flat < q[i+1])
    mean_err.append(abs_error[mask].mean())

plt.figure(figsize=(6, 4))
plt.bar(["Q1(low)", "Q2", "Q3", "Q4(high)"], mean_err)
plt.ylabel("Mean Absolute Error")
plt.title("Error vs Total Uncertainty Quantile")
plt.tight_layout()
plt.savefig(f"{path}/std_total_quantile_error.png", dpi=300)
plt.close()


plt.figure(figsize=(6,4))
plt.hist(std_alea_flat, bins=100, density=True)
plt.xlabel("Aleatoric std")
plt.ylabel("Density")
plt.title("Distribution of Aleatoric Uncertainty")
plt.tight_layout()
plt.savefig(f"{path}/hist_aleatoric_std.png", dpi=300)
plt.close()

plt.figure(figsize=(6,4))
plt.hist(std_epi_flat, bins=100, density=True)
plt.xlabel("Epistemic std")
plt.ylabel("Density")
plt.title("Distribution of Epistemic Uncertainty")
plt.tight_layout()
plt.savefig(f"{path}/hist_epistemic_std.png", dpi=300)
plt.close()

plt.figure(figsize=(6,4))
plt.hist(std_alea_flat, bins=100, density=True, alpha=0.6, label="Aleatoric")
plt.hist(std_epi_flat,  bins=100, density=True, alpha=0.6, label="Epistemic")
plt.xlabel("Predicted std")
plt.ylabel("Density")
plt.title("Overlay Distribution of Aleatoric and Epistemic Uncertainty")
plt.legend()
plt.tight_layout()
plt.savefig(f"{path}/hist_alea_epi_overlay.png", dpi=300)
plt.close()



# flatten
residual = (y_test - mean_pred).reshape(-1)
std_alea_flat = std_alea.reshape(-1)

# avoid numerical issues
mask = std_alea_flat > 1e-6
z = residual[mask] / std_alea_flat[mask]   # standardized residual

plt.figure(figsize=(6,4))
plt.hist(z, bins=100, density=True, alpha=0.6, label="Standardized residual")

# standard normal pdf
x = np.linspace(-5, 5, 500)
plt.plot(x, 1/np.sqrt(2*np.pi) * np.exp(-0.5*x**2),
         'r--', label="N(0,1)")

plt.xlabel("z")
plt.ylabel("Density")
plt.title("Standardized Residuals (Aleatoric Noise)")
plt.legend()
plt.tight_layout()
plt.savefig(f"{path}/aleatoric_standardized_residual_hist.png", dpi=300)
plt.close()
import scipy.stats as stats

plt.figure(figsize=(5,5))
stats.probplot(z, dist="norm", plot=plt)
plt.title("Q-Q Plot of Aleatoric Standardized Residuals")
plt.tight_layout()
plt.savefig(f"{path}/aleatoric_qq_plot.png", dpi=300)
plt.close()



from scipy.stats import t

# z 是你已经算好的 standardized residual
df_t, loc_t, scale_t = t.fit(z)

print(f"Student-t fit: df={df_t:.2f}, loc={loc_t:.3f}, scale={scale_t:.3f}")

import matplotlib.pyplot as plt
import numpy as np

plt.figure(figsize=(5,5))
theoretical = t.ppf(
    np.linspace(0.01, 0.99, len(z)),
    df=df_t, loc=loc_t, scale=scale_t
)
plt.scatter(theoretical, np.sort(z), s=5)
plt.plot(theoretical, theoretical, 'r--')
plt.xlabel("Theoretical quantiles (Student-t)")
plt.ylabel("Ordered values")
plt.title("Q–Q Plot vs Student-t")
plt.tight_layout()
plt.savefig(f"{path}/aleatoric_qq_student_t.png", dpi=300)
plt.close()



from scipy.stats import gennorm

beta_gn, loc_gn, scale_gn = gennorm.fit(z)
print(f"Generalized Normal: beta={beta_gn:.2f}, loc={loc_gn:.3f}, scale={scale_gn:.3f}")

theoretical = gennorm.ppf(
    np.linspace(0.01, 0.99, len(z)),
    beta_gn, loc=loc_gn, scale=scale_gn
)

plt.figure(figsize=(5,5))
plt.scatter(theoretical, np.sort(z), s=5)
plt.plot(theoretical, theoretical, 'r--')
plt.title("Q–Q Plot vs Generalized Normal")
plt.tight_layout()
plt.savefig(f"{path}/aleatoric_qq_gennorm.png", dpi=300)
plt.close()

print("Done.")