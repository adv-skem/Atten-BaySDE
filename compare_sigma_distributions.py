import numpy as np
import matplotlib.pyplot as plt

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
for name, path in paths.items():
    sigma = np.load(path)
    sigma_data[name] = sigma.reshape(-1)

    print(
        f"{name:18s} | mean={sigma.mean():.4f}, "
        f"std={sigma.std():.4f}, "
        f"min={sigma.min():.4f}, "
        f"max={sigma.max():.4f}"
    )

# ======================================================
# 统一画分布（density）
# ======================================================
plt.figure(figsize=(7, 5))

bins = 80

for name, sigma in sigma_data.items():
    plt.hist(
        sigma,
        bins=bins,
        density=True,
        histtype="step",
        linewidth=1,
        label=name
    )

plt.xlabel("Predictive Uncertainty σ")
plt.ylabel("Density")
plt.title("Comparison of Predictive Uncertainty Distributions")
plt.legend()
plt.tight_layout()

plt.savefig("sigma_distribution_comparison.png", dpi=300)
plt.show()

# ======================================================
# 统一画分布（density，聚焦 0–0.5）
# ======================================================
plt.figure(figsize=(12, 4))   # 横向拉长

bins = 120                    # 提高横轴分辨率

for name, sigma in sigma_data.items():
    plt.hist(
        sigma,
        bins=bins,
        range=(0, 0.5),        # 只统计 0–0.5
        density=True,
        histtype="step",
        linewidth=2,
        label=name
    )

plt.xlim(0, 0.5)
plt.xlabel("Predictive Uncertainty σ")
plt.ylabel("Density")
plt.title("Comparison of Predictive Uncertainty Distributions (σ ∈ [0, 0.5])")
plt.legend(ncol=2)            # 横向图例更紧凑
plt.tight_layout()

plt.savefig("sigma_distribution_comparison_zoomed.png", dpi=300)
plt.show()


from scipy import stats
from scipy.stats import entropy

def fit_distribution(name, sigma):
    """
    根据模型类型拟合分布
    """
    if "Euler" in name:
        # 正态分布
        mu, std = stats.norm.fit(sigma)
        dist = stats.norm(loc=mu, scale=std)
        dist_name = "Normal"
        params = (mu, std)
    else:
        # log-normal（注意 fit 返回的是 shape, loc, scale）
        shape, loc, scale = stats.lognorm.fit(sigma, floc=0)
        dist = stats.lognorm(s=shape, loc=loc, scale=scale)
        dist_name = "LogNormal"
        params = (shape, scale)

    return dist, dist_name, params

# ======================================================
# 分布拟合可视化（0–0.5 区间）
# ======================================================
x = np.linspace(1e-4, 0.5, 1000)

plt.figure(figsize=(12, 4))

for name, sigma in sigma_data.items():
    dist, dist_name, params = fit_distribution(name, sigma)
    pdf = dist.pdf(x)

    plt.plot(
        x, pdf,
        linewidth=2,
        label=f"{name} ({dist_name})"
    )

plt.xlim(0, 0.5)
plt.xlabel("Predictive Uncertainty σ")
plt.ylabel("Density")
plt.title("Fitted Distributions of Predictive Uncertainty")
plt.legend(ncol=2)
plt.tight_layout()
plt.savefig("sigma_distribution_fitted.png", dpi=300)
plt.show()

# ======================================================
# KL 散度计算（对 TCN + NLL）
# ======================================================
baseline_name = "TCN + NLL"
baseline_dist, _, _ = fit_distribution(
    baseline_name,
    sigma_data[baseline_name]
)

kl_results = {}

for name, sigma in sigma_data.items():
    dist, _, _ = fit_distribution(name, sigma)

    # 在公共 support 上计算 KL
    p = baseline_dist.pdf(x)
    q = dist.pdf(x)

    # 数值稳定
    p = p / p.sum()
    q = q / q.sum()

    kl = entropy(p, q)
    kl_results[name] = kl

# 打印结果
print("\nKL divergence w.r.t TCN + NLL:")
for name, kl in kl_results.items():
    print(f"{name:20s} : KL = {kl:.4f}")
