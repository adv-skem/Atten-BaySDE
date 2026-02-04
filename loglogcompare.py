import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import gaussian_kde, norm

eps = 1e-6
# ======================================================
# σ 文件路径
# ======================================================
paths = {
    "Attention + CN": "/work/home/scnwxs4bdd/users/shao_yuan/GZX/RecoverFormer/02_lr_NetFormer_CDSDE_REST1_CN/sigma_pred_seed0.npy",
    "Attention + BDF2": "/work/home/scnwxs4bdd/users/shao_yuan/GZX/RecoverFormer/02_lr_NetFormer_BDFSDE_REST1_CN/sigma_pred_seed0.npy",
    "TCN + NLL": "/work/home/scnwxs4bdd/users/shao_yuan/GZX/RecoverFormer/01_TCN_REST1_with_uncertainty/sigma_pred.npy",
    "LSTM + NLL": "/work/home/scnwxs4bdd/users/shao_yuan/GZX/RecoverFormer/01_LSTM_REST1_with_uncertainty/sigma_pred.npy",
    "Attention + Euler": "/work/home/scnwxs4bdd/users/shao_yuan/GZX/RecoverFormer/02_lr_NetFormer_SDE_REST1/sigma_pred_seed0.npy",
}

# ======================================================
# 读取并拉平
# ======================================================
sigma_data = {}
print("Basic statistics:")
for name, path in paths.items():
    sigma = np.load(path).reshape(-1)
    sigma_data[name] = sigma
    print(
        f"{name:18s} | mean={sigma.mean():.4f}, "
        f"std={sigma.std():.4f}, "
        f"min={sigma.min():.4f}, "
        f"max={sigma.max():.4f}"
    )
models_to_show = [
    "Attention + CN",
    "Attention + BDF2",
    "TCN + NLL",
    "LSTM + NLL",
    "Attention + Euler",
]

plt.figure(figsize=(12, 6))

for i, name in enumerate(models_to_show):
    sigma = sigma_data[name]
    
    # 二次 log
    log_sigma = np.log(sigma + eps)
    loglog_sigma = np.log(np.abs(log_sigma) + eps)

    kde = gaussian_kde(loglog_sigma)
    x = np.linspace(loglog_sigma.min(), loglog_sigma.max(), 500)

    mu, std = loglog_sigma.mean(), loglog_sigma.std()
    normal_pdf = norm.pdf(x, mu, std)

    plt.subplot(2, 3, i + 1)
    plt.plot(x, kde(x), label="Empirical KDE")
    plt.plot(x, normal_pdf, "--", label="Normal fit")
    plt.title(name)
    plt.xlabel("log |log σ|")
    plt.ylabel("Density")
    plt.legend(fontsize=8)

plt.suptitle("Second-Order Log-Space Diagnostics of Predictive Uncertainty", y=1.02)
plt.tight_layout()
plt.savefig("double_log_diagnostics.png", dpi=300)
plt.show()


from scipy import stats
from scipy.stats import gaussian_kde
import numpy as np
import matplotlib.pyplot as plt

# =========================
# Gamma 检验工具函数
# =========================
def fit_gamma_mle(x):
    """
    Gamma MLE fit with loc fixed to 0 (common for positive-scale variables).
    Returns dist object and params (shape k, scale theta).
    """
    x = x[np.isfinite(x)]
    x = x[x > 0]
    k, loc, theta = stats.gamma.fit(x, floc=0)
    dist = stats.gamma(a=k, loc=0, scale=theta)
    return dist, (k, theta)

def aic_of_dist(dist, x):
    loglik = np.sum(dist.logpdf(x))
    k = len(dist.args)  # number of parameters
    return 2*k - 2*loglik

def ks_gof(dist, x):
    # one-sample KS test against fitted distribution
    # Note: KS is approximate since params are estimated; still useful comparatively.
    D, p = stats.kstest(x, dist.cdf)
    return D, p

def qqplot_gamma(x, dist, ax, title):
    """
    Gamma Q-Q plot: empirical quantiles vs theoretical gamma quantiles
    """
    x = np.sort(x)
    n = len(x)
    probs = (np.arange(1, n+1) - 0.5) / n
    theo = dist.ppf(probs)

    ax.scatter(theo, x, s=6, alpha=0.35)
    # reference line
    lo = max(np.min(theo), np.min(x))
    hi = min(np.max(theo), np.max(x))
    ax.plot([lo, hi], [lo, hi], color="red", linewidth=1)
    ax.set_title(title)
    ax.set_xlabel("Theoretical quantiles (Gamma)")
    ax.set_ylabel("Empirical quantiles")

def kde_vs_gamma_plot(x, dist, ax, title, x_max=None):
    x = x[np.isfinite(x)]
    x = x[x > 0]

    if x_max is None:
        x_max = np.quantile(x, 0.995)

    grid = np.linspace(np.min(x), x_max, 800)
    kde = gaussian_kde(x)
    ax.plot(grid, kde(grid), label="Empirical KDE", linewidth=2)
    ax.plot(grid, dist.pdf(grid), "--", label="Gamma fit", linewidth=2)
    ax.set_title(title)
    ax.set_xlabel("value")
    ax.set_ylabel("density")
    ax.legend(fontsize=8)

def tail_metrics(x):
    x = x[np.isfinite(x)]
    x = x[x > 0]
    q90, q95, q99 = np.quantile(x, [0.90, 0.95, 0.99])
    # tail heaviness proxies
    return {
        "Q90": q90,
        "Q95": q95,
        "Q99": q99,
        "Q99/Q90": q99 / (q90 + 1e-12),
        "Q99-Q95": q99 - q95,
    }

# =========================
# 对每个模型：检验 sigma 与 sigma^2 的 Gamma
# =========================
results = {}

for name in models_to_show:
    sigma = sigma_data[name]
    sigma = sigma[np.isfinite(sigma)]
    sigma = sigma[sigma > 0]

    var = sigma**2

    # Fit gamma
    gamma_sigma, (k_s, th_s) = fit_gamma_mle(sigma)
    gamma_var,   (k_v, th_v) = fit_gamma_mle(var)

    # GOF
    aic_s = aic_of_dist(gamma_sigma, sigma)
    aic_v = aic_of_dist(gamma_var, var)

    D_s, p_s = ks_gof(gamma_sigma, sigma)
    D_v, p_v = ks_gof(gamma_var, var)

    tm_s = tail_metrics(sigma)
    tm_v = tail_metrics(var)

    results[name] = {
        "sigma": {"k": k_s, "theta": th_s, "AIC": aic_s, "KS_D": D_s, "KS_p": p_s, **tm_s},
        "sigma2": {"k": k_v, "theta": th_v, "AIC": aic_v, "KS_D": D_v, "KS_p": p_v, **tm_v},
    }

# =========================
# 打印汇总（论文友好）
# =========================
print("\nGamma-fit diagnostics (sigma vs sigma^2):")
for name in models_to_show:
    r = results[name]
    print(f"\n{name}")
    print("  sigma : "
          f"k={r['sigma']['k']:.3f}, theta={r['sigma']['theta']:.5f}, "
          f"AIC={r['sigma']['AIC']:.1f}, KS_D={r['sigma']['KS_D']:.3f}, KS_p={r['sigma']['KS_p']:.2e}, "
          f"Q99/Q90={r['sigma']['Q99/Q90']:.3f}")
    print("  sigma2: "
          f"k={r['sigma2']['k']:.3f}, theta={r['sigma2']['theta']:.5f}, "
          f"AIC={r['sigma2']['AIC']:.1f}, KS_D={r['sigma2']['KS_D']:.3f}, KS_p={r['sigma2']['KS_p']:.2e}, "
          f"Q99/Q90={r['sigma2']['Q99/Q90']:.3f}")

# =========================
# 可视化：每个模型两行（sigma / sigma^2）
# 1) KDE vs Gamma (聚焦主体)
# 2) Gamma Q-Q plot (检验尾部/整体形态)
# =========================
fig, axes = plt.subplots(len(models_to_show), 4, figsize=(16, 3.2*len(models_to_show)))

for i, name in enumerate(models_to_show):
    sigma = sigma_data[name]
    sigma = sigma[np.isfinite(sigma)]
    sigma = sigma[sigma > 0]
    var = sigma**2

    gamma_sigma, _ = fit_gamma_mle(sigma)
    gamma_var, _   = fit_gamma_mle(var)

    # KDE vs Gamma
    kde_vs_gamma_plot(sigma, gamma_sigma, axes[i,0], f"{name} | sigma (KDE vs Gamma)", x_max=np.quantile(sigma, 0.995))
    kde_vs_gamma_plot(var,   gamma_var,   axes[i,1], f"{name} | sigma^2 (KDE vs Gamma)", x_max=np.quantile(var, 0.995))

    # Q-Q plots
    qqplot_gamma(sigma, gamma_sigma, axes[i,2], f"{name} | sigma (Gamma Q-Q)")
    qqplot_gamma(var,   gamma_var,   axes[i,3], f"{name} | sigma^2 (Gamma Q-Q)")

plt.tight_layout()
plt.savefig("gamma_diagnostics_sigma_and_sigma2.png", dpi=300)
plt.show()
