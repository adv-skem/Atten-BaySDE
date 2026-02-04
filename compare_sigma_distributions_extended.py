import numpy as np
import matplotlib.pyplot as plt
from scipy import stats
from scipy.stats import entropy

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

# ======================================================
# 多分布候选拟合
# ======================================================
def fit_candidates(sigma):
    fits = {}

    # Normal
    mu, std = stats.norm.fit(sigma)
    fits["Normal"] = stats.norm(mu, std)

    # LogNormal
    s, loc, scale = stats.lognorm.fit(sigma, floc=0)
    fits["LogNormal"] = stats.lognorm(s, loc=loc, scale=scale)

    # Gamma
    a, loc, scale = stats.gamma.fit(sigma, floc=0)
    fits["Gamma"] = stats.gamma(a, loc=loc, scale=scale)

    # Weibull
    c, loc, scale = stats.weibull_min.fit(sigma, floc=0)
    fits["Weibull"] = stats.weibull_min(c, loc=loc, scale=scale)

    # Generalized Gamma
    try:
        a, c, loc, scale = stats.gengamma.fit(sigma, floc=0)
        fits["GenGamma"] = stats.gengamma(a, c, loc=loc, scale=scale)
    except Exception:
        pass

    return fits

def compute_aic(dist, sigma):
    loglik = np.sum(dist.logpdf(sigma))
    k = len(dist.args)
    return 2 * k - 2 * loglik

# ======================================================
# AIC 比较：分布形态是否“必然偏尾”
# ======================================================
print("\nAIC-based distribution comparison:")
best_fits = {}

for name, sigma in sigma_data.items():
    fits = fit_candidates(sigma)
    aic_scores = {
        dist_name: compute_aic(dist, sigma)
        for dist_name, dist in fits.items()
    }

    best = min(aic_scores, key=aic_scores.get)
    best_fits[name] = (best, fits[best])

    print(f"\n{name}")
    for k, v in sorted(aic_scores.items(), key=lambda x: x[1]):
        print(f"  {k:10s} | AIC = {v:.1f}")
    print(f"  --> Best fit: {best}")

# ======================================================
# 分布拟合可视化（代表性模型）
# ======================================================
x = np.linspace(1e-4, 0.5, 1000)

for name in ["Attention + CN", "Attention + Euler"]:
    sigma = sigma_data[name]
    fits = fit_candidates(sigma)

    plt.figure(figsize=(10, 4))
    plt.hist(
        sigma, bins=120, range=(0, 0.5),
        density=True, alpha=0.3, label="Empirical"
    )

    for dist_name, dist in fits.items():
        plt.plot(x, dist.pdf(x), label=dist_name)

    plt.title(f"Distribution Fitting for {name}")
    plt.xlabel("Predictive Uncertainty σ")
    plt.ylabel("Density")
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"sigma_fit_{name.replace(' ', '_')}.png", dpi=300)
    plt.close()

# ======================================================
# KL 散度（基于最优分布，而非强行 log-normal）
# ======================================================
baseline_name = "TCN + NLL"
baseline_dist_name, baseline_dist = best_fits[baseline_name]

p = baseline_dist.pdf(x)
p = p / p.sum()

print("\nKL divergence w.r.t TCN + NLL (best-fit distributions):")

for name, (dist_name, dist) in best_fits.items():
    q = dist.pdf(x)
    q = q / q.sum()
    kl = entropy(p, q)
    print(f"{name:18s} | {dist_name:9s} | KL = {kl:.4f}")

# ======================================================
# Q-Q plot：log(σ) 是否服从正态分布
# ======================================================
import scipy.stats as stats

plt.figure(figsize=(10, 8))

models_to_show = [
    "Attention + CN",
    "Attention + BDF2",
    "TCN + NLL",
    "LSTM + NLL",
    "Attention + Euler",
]

for i, name in enumerate(models_to_show, 1):
    sigma = sigma_data[name]
    log_sigma = np.log(sigma[sigma > 0])

    plt.subplot(3, 2, i)
    stats.probplot(log_sigma, dist="norm", plot=plt)
    plt.title(name)

plt.suptitle("Q–Q Plots of log(σ): Normality in Log-Space", fontsize=14)
plt.tight_layout(rect=[0, 0, 1, 0.96])
plt.savefig("sigma_logspace_qqplots.png", dpi=300)
plt.close()


# ======================================================
# KDE in log-space（单模型清晰展示）
# ======================================================
plt.figure(figsize=(12, 8))

for i, name in enumerate(models_to_show, 1):
    sigma = sigma_data[name]
    log_sigma = np.log(sigma[sigma > 0])

    plt.subplot(3, 2, i)
    x = np.linspace(log_sigma.min(), log_sigma.max(), 1000)

    # KDE
    kde = stats.gaussian_kde(log_sigma)
    plt.plot(x, kde(x), label="Empirical KDE")

    # Normal fit
    mu, std = stats.norm.fit(log_sigma)
    plt.plot(x, stats.norm.pdf(x, mu, std), "--", label="Normal fit")

    plt.title(name)
    plt.xlabel("log σ")
    plt.ylabel("Density")
    plt.legend()

plt.suptitle("Log-space Density of Predictive Uncertainty", fontsize=14)
plt.tight_layout(rect=[0, 0, 1, 0.96])
plt.savefig("sigma_logspace_kde.png", dpi=300)
plt.close()
