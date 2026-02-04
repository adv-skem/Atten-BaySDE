"""
Variational Bayesian NetFormer-SDE (single-file script)

Key change vs your current code:
- Replace point-estimate sigma with a variational posterior over log-variance:
    q(log_var | x) = Normal(m(x), s(x))
  with a Normal prior:
    p(log_var) = Normal(mu0, s0)
- Train by minimizing:
    E_q[GaussianNLL(y | mean, var=exp(log_var))] + beta * KL(q || p)

This yields a "Bayesian" noise term in the sense that log_var has a posterior distribution (per sample / ROI),
rather than a single fitted value.

Notes:
- This is variational Bayes over the noise only (aleatoric). The mean network remains deterministic.
- If you also want epistemic uncertainty, use ensembles / Bayesian weights / dropout inference, etc.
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
# 路径 & 参数
# =========================
path = "./03_vb_NetFormer_SDE_REST1"
os.makedirs(path, exist_ok=True)

H = 8
num_epochs = 800
batch_size = 80
lr = 1e-3
seeds = np.arange(1)

# Variational / Bayes settings
beta_kl = 1.0                # KL weight (you can try 0.1 ~ 1.0)
prior_mu = -2.0              # prior mean for log_var (roughly var ~ exp(-2)=0.135, std~0.367)
prior_std = 1.0              # prior std for log_var
num_mc_train = 1             # Monte Carlo samples for E_q in training
num_mc_test = 20             # Monte Carlo samples for predictive bands

eps_var = 1e-6               # numerical stability for variance

# =========================
# 读取数据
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
# 标准化（基于训练段）
# =========================
i_tc_T = i_tc.T
train_T = int(0.8 * i_tc_T.shape[0])

scaler = StandardScaler()
scaler.fit(i_tc_T[:train_T])
i_tc_T = scaler.transform(i_tc_T)
i_tc = i_tc_T.T.astype(np.float32)

# =========================
# 构造滑动窗口
# =========================
# =========================
# 构造滑动窗口
# =========================
inputs = torch.from_numpy(
    np.stack([i_tc[:, t:t + H] for t in range(T - H)])
).float()  # (N, nvar, H)

targets = torch.from_numpy(
    np.stack([i_tc[:, t + H] for t in range(T - H)])
).float().unsqueeze(-1)  # (N, nvar, 1)

N = inputs.shape[0]
train_N = int(0.8 * N)

### NEW: 每个样本的时间点索引 ###
all_idx = torch.arange(N).long()

train_dataset = TensorDataset(
    inputs[:train_N],
    targets[:train_N],
    all_idx[:train_N]
)
test_dataset = TensorDataset(
    inputs[train_N:],
    targets[train_N:],
    all_idx[train_N:]
)


### NEW ###
class TimePointPrior(nn.Module):
    """
    每个时间点 t 一个 prior:
        p_t(log_var) = Normal(mu_t, std_t)

    mu_t, std_t 再受群体超先验约束（partial pooling）
    """
    def __init__(self, num_points, init_mu=-2.0, init_std=1.0):
        super().__init__()

        self.prior_mu = nn.Embedding(num_points, 1)
        self.prior_mu.weight.data.fill_(init_mu)

        self.prior_logstd = nn.Embedding(num_points, 1)
        self.prior_logstd.weight.data.fill_(np.log(init_std))

        self.softplus = nn.Softplus()

    def forward(self, idx):
        # idx: (B,)
        mu_t = self.prior_mu(idx).unsqueeze(1)       # (B,1,1)
        logstd_t = self.prior_logstd(idx).unsqueeze(1)
        std_t = self.softplus(logstd_t) + 1e-4
        return mu_t, std_t
### NEW ###
def vb_gaussian_nll_timeprior(
    y, mean,
    logv_mu, logv_std,
    prior_mu_t, prior_std_t,
    beta=1.0, mc_samples=1,
    # hyper-prior (group-level)
    hyper_mu0=-2.0,
    hyper_tau_mu=0.5,
    hyper_logstd0=0.0,
    hyper_tau_logstd=0.5,
    lambda_hyper=1.0
):
    # -------- E_q[NLL] --------
    nll_accum = 0.0
    for _ in range(mc_samples):
        eps = torch.randn_like(logv_mu)
        log_var = logv_mu + logv_std * eps
        var = torch.exp(log_var).clamp_min(eps_var)
        nll = 0.5 * (((y - mean) ** 2) / var + torch.log(var))
        nll_accum += nll.mean()
    nll_exp = nll_accum / mc_samples

    # -------- KL(q || p_t) --------
    kl_q_pt = kl_normal_normal(
        logv_mu, logv_std,
        prior_mu_t, prior_std_t
    ).mean()

    # -------- hyper-prior on mu_t --------
    mu0 = torch.as_tensor(hyper_mu0, device=prior_mu_t.device)
    tau_mu = torch.as_tensor(hyper_tau_mu, device=prior_mu_t.device)
    hyper_mu_pen = 0.5 * ((prior_mu_t - mu0) ** 2 / tau_mu ** 2).mean()

    # -------- hyper-prior on log std_t --------
    logstd_t = torch.log(prior_std_t)
    logstd0 = torch.as_tensor(hyper_logstd0, device=prior_mu_t.device)
    tau_ls = torch.as_tensor(hyper_tau_logstd, device=prior_mu_t.device)
    hyper_std_pen = 0.5 * ((logstd_t - logstd0) ** 2 / tau_ls ** 2).mean()

    hyper_pen = hyper_mu_pen + hyper_std_pen

    return nll_exp + beta * kl_q_pt + lambda_hyper * hyper_pen
# =========================
# Attention 模块（与你原来一致）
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
# Variational Bayes SDE-NetFormer (noise only)
# =========================
class NetFormerSDE_VB(nn.Module):
    """
    Outputs:
      mu:          (B, nvar, 1)  mean increment (same usage as your code)
      logv_mu:     (B, nvar, 1)  posterior mean of log_var
      logv_std:    (B, nvar, 1)  posterior std of log_var (positive)
      attn:        (B, nvar, nvar)
    """
    def __init__(self, nvar, input_dim, emb_dim):
        super().__init__()
        self.attn = SingleHeadAttention(nvar, input_dim, emb_dim)

        # mean head: keep as identity (same behavior as your current)
        self.mu_head = nn.Identity()

        # variational posterior over log-variance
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
# VB loss: E_q[NLL] + beta * KL(q||p)
# =========================
def kl_normal_normal(mu_q, std_q, mu_p, std_p):
    """
    KL( Normal(mu_q, std_q^2) || Normal(mu_p, std_p^2) )
    closed form, elementwise.
    """
    var_q = std_q ** 2
    var_p = std_p ** 2
    return torch.log(std_p / std_q) + (var_q + (mu_q - mu_p) ** 2) / (2.0 * var_p) - 0.5


def vb_gaussian_nll(y, mean, logv_mu, logv_std, beta=1.0, mc_samples=1,
                    prior_mu=-2.0, prior_std=1.0):
    """
    y, mean:      (B,nvar,1)
    logv_mu/std:  (B,nvar,1)
    Returns scalar loss.
    """
    # Monte Carlo for expectation under q(log_var|x)
    # log_var = logv_mu + logv_std * eps
    nll_accum = 0.0
    for _ in range(mc_samples):
        eps = torch.randn_like(logv_mu)
        log_var = logv_mu + logv_std * eps
        var = torch.exp(log_var).clamp_min(eps_var)

        # Gaussian NLL (no constant term)
        nll = 0.5 * (((y - mean) ** 2) / var + torch.log(var))
        nll_accum = nll_accum + nll.mean()

    nll_exp = nll_accum / float(mc_samples)

    # KL term: q(log_var|x) || p(log_var)
    mu_p = torch.as_tensor(prior_mu, device=logv_mu.device, dtype=logv_mu.dtype)
    std_p = torch.as_tensor(prior_std, device=logv_mu.device, dtype=logv_mu.dtype)

    kl = kl_normal_normal(logv_mu, logv_std, mu_p, std_p).mean()

    return nll_exp + beta * kl


# =========================
# Train / Eval
# =========================
def train_epoch(loader, model, time_prior, optimizer, device):
    model.train()
    losses = []
    for x, y, idx in loader:
        x, y, idx = x.to(device), y.to(device), idx.to(device)
        x_last = x[:, :, -1:].contiguous()

        mu, logv_mu, logv_std, _ = model(x)
        mean_next = x_last + mu

        prior_mu_t, prior_std_t = time_prior(idx)
        prior_mu_t = prior_mu_t.expand(-1, nvar, -1)
        prior_std_t = prior_std_t.expand(-1, nvar, -1)

        loss = vb_gaussian_nll_timeprior(
            y, mean_next,
            logv_mu, logv_std,
            prior_mu_t, prior_std_t,
            beta=beta_kl,
            mc_samples=num_mc_train,
            hyper_mu0=prior_mu,
            hyper_tau_mu=0.5,
            hyper_logstd0=np.log(prior_std),
            hyper_tau_logstd=0.5,
            lambda_hyper=1.0
        )

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(loss.item())

    return np.mean(losses)


def eval_epoch(loader, model, time_prior, device):
    model.eval()
    losses = []
    with torch.no_grad():
        for x, y, idx in loader:
            x, y, idx = x.to(device), y.to(device), idx.to(device)
            x_last = x[:, :, -1:].contiguous()

            mu, logv_mu, logv_std, _ = model(x)
            mean_next = x_last + mu

            prior_mu_t, prior_std_t = time_prior(idx)
            prior_mu_t = prior_mu_t.expand(-1, nvar, -1)
            prior_std_t = prior_std_t.expand(-1, nvar, -1)

            loss = vb_gaussian_nll_timeprior(
                y, mean_next,
                logv_mu, logv_std,
                prior_mu_t, prior_std_t,
                beta=beta_kl,
                mc_samples=1,
                hyper_mu0=prior_mu,
                hyper_tau_mu=0.5,
                hyper_logstd0=np.log(prior_std),
                hyper_tau_logstd=0.5,
                lambda_hyper=1.0
            )
            losses.append(loss.item())

    return np.mean(losses)



# =========================
# 推断：从 q(log_var|x) 采样得到预测区间
# =========================
@torch.no_grad()
def predict_with_mc(model, x, device, mc_samples=20):
    """
    Returns:
      mean_pred: (N, nvar) deterministic mean
      std_pred:  (N, nvar) predictive std from noise posterior (aleatoric)
      attn:      (N, nvar, nvar)
    """
    model.eval()
    x = x.to(device)
    x_last = x[:, :, -1:].contiguous()

    mu, logv_mu, logv_std, attn = model(x)
    mean_next = x_last + mu  # (N,nvar,1)

    # sample log_var, then var, then std
    std_samples = []
    for _ in range(mc_samples):
        eps = torch.randn_like(logv_mu)
        log_var = logv_mu + logv_std * eps
        var = torch.exp(log_var).clamp_min(eps_var)
        std_samples.append(torch.sqrt(var))

    std_stack = torch.stack(std_samples, dim=0)  # (S,N,nvar,1)

    # Use posterior predictive std as E_q[std] or sqrt(E_q[var]).
    # Prefer sqrt(E[var]) for predictive variance stability:
    var_stack = std_stack ** 2
    std_pred = torch.sqrt(var_stack.mean(dim=0))  # (N,nvar,1)

    mean_pred = mean_next
    return (
        mean_pred.squeeze(-1).cpu().numpy(),
        std_pred.squeeze(-1).cpu().numpy(),
        attn.cpu().numpy()
    )


# =========================
# 训练主流程
# =========================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

for seed in seeds:
    torch.manual_seed(int(seed))
    np.random.seed(int(seed))
    print(f"Seed {seed}")

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size)

    model = NetFormerSDE_VB(nvar, H, nvar).to(device)
    time_prior = TimePointPrior(
        num_points=N,
        init_mu=prior_mu,
        init_std=prior_std
    ).to(device)
    optimizer = optim.Adam(
        list(model.parameters()) + list(time_prior.parameters()),
        lr=lr
    )

    train_losses, test_losses = [], []

    for epoch in tqdm(range(num_epochs)):
        train_losses.append(
            train_epoch(train_loader, model, time_prior, optimizer, device)
        )
        test_losses.append(
            eval_epoch(test_loader, model, time_prior, device)
        )   
    # =========================
    # Loss 曲线
    # =========================
    plt.semilogy(train_losses, label="train")
    plt.semilogy(test_losses, label="test")
    plt.legend()
    plt.title("VB NetFormer-SDE: E[NLL]+beta*KL")
    plt.tight_layout()
    plt.savefig(f"{path}/loss_seed{seed}.png", dpi=300)
    plt.close()

    # =========================
    # 推断（MC）
    # =========================
    x_test = inputs[train_N:]
    y_test = targets[train_N:].cpu().numpy()[:, :, 0]

    mean_pred, std_pred, attn = predict_with_mc(model, x_test, device, mc_samples=num_mc_test)

    print("R2:", r2_score(y_test, mean_pred))

    np.save(f"{path}/mean_pred_seed{seed}.npy", mean_pred)
    np.save(f"{path}/std_pred_seed{seed}.npy", std_pred)
    np.save(f"{path}/attn_seed{seed}.npy", attn)

    # =========================
    # 时间序列 + 不确定性
    # =========================
    roi = 0
    T_plot = 400
    t = np.arange(T_plot)

    plt.figure(figsize=(10, 4))
    plt.plot(y_test[-T_plot:, roi], label="GT")
    plt.plot(mean_pred[-T_plot:, roi], "--", label="Mean")

    upper = mean_pred[-T_plot:, roi] + 2 * std_pred[-T_plot:, roi]
    lower = mean_pred[-T_plot:, roi] - 2 * std_pred[-T_plot:, roi]
    plt.fill_between(t, lower, upper, alpha=0.3, label="±2 std (VB noise)")

    plt.legend()
    plt.title(f"VB Prediction ROI {roi + 1}")
    plt.tight_layout()
    plt.savefig(f"{path}/timeseries_VB_ROI{roi + 1}_seed{seed}.png", dpi=300)
    plt.close()

    # =========================
    # 可视化 1：单 ROI 的 std 时间序列
    # =========================
    plt.figure(figsize=(10, 4))
    plt.plot(std_pred[-T_plot:, roi], label="Predicted std (VB)")
    plt.xlabel("Time")
    plt.ylabel("std (predictive noise)")
    plt.title(f"VB Predictive Noise (std) over Time - ROI {roi + 1}")
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"{path}/std_timeseries_ROI{roi + 1}_seed{seed}.png", dpi=300)
    plt.close()

    # =========================
    # 可视化 2：std 的整体分布（直方图）
    # =========================
    std_all = std_pred.reshape(-1)
    plt.figure(figsize=(6, 4))
    plt.hist(std_all, bins=50, density=True, alpha=0.7)
    plt.xlabel("std")
    plt.ylabel("Density")
    plt.title("Distribution of VB Predictive Noise (std)")
    plt.tight_layout()
    plt.savefig(f"{path}/std_distribution_seed{seed}.png", dpi=300)
    plt.close()

    # =========================
    # 可视化 3：std vs |error|
    # =========================
    abs_error = np.abs(mean_pred - y_test)
    plt.figure(figsize=(5, 5))
    plt.scatter(
        std_pred.reshape(-1),
        abs_error.reshape(-1),
        s=5,
        alpha=0.3
    )
    plt.xlabel("Predicted std (VB)")
    plt.ylabel("|Prediction Error|")
    plt.title("VB Noise vs Prediction Error")
    plt.tight_layout()
    plt.savefig(f"{path}/std_vs_error_seed{seed}.png", dpi=300)
    plt.close()

    # =========================
    # std 分位数分组误差分析
    # =========================
    std_flat = std_pred.reshape(-1)
    error_flat = abs_error.reshape(-1)

    quantiles = np.quantile(std_flat, [0, 0.25, 0.5, 0.75, 1.0])

    mean_err = []
    for i in range(4):
        mask = (std_flat >= quantiles[i]) & (std_flat < quantiles[i + 1])
        mean_err.append(error_flat[mask].mean())

    plt.figure(figsize=(6, 4))
    plt.bar(
        ["Q1 (low)", "Q2", "Q3", "Q4 (high)"],
        mean_err
    )
    plt.ylabel("Mean Absolute Error")
    plt.title("Error vs VB Noise Quantile")
    plt.tight_layout()
    plt.savefig(f"{path}/std_quantile_error_seed{seed}.png", dpi=300)
    plt.close()

print("Done.")
