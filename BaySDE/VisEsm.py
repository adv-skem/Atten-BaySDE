import numpy as np
import matplotlib.pyplot as plt

path = "04_vb_ensemble_NetFormer_SDE_REST1"

mean = np.load(f"{path}/mean_pred.npy")        # (N, nvar)
std_epi = np.load(f"{path}/std_epi.npy")       # (N, nvar)
std_alea = np.load(f"{path}/std_alea.npy")     # (N, nvar)
std_total = np.load(f"{path}/std_total.npy")   # (N, nvar)

roi = 0
T_plot = 400
t = np.arange(T_plot)

mu = mean[-T_plot:, roi]
se = std_epi[-T_plot:, roi]
sa = std_alea[-T_plot:, roi]
st = std_total[-T_plot:, roi]

# =========================================================
# 1. Ensemble epistemic spread (你已有，保留)
# =========================================================
plt.figure(figsize=(10,4))
plt.plot(mu, color="black", label="Ensemble mean")
plt.fill_between(
    t, mu - 2*se, mu + 2*se,
    alpha=0.4, color="orange",
    label="Epistemic spread (±2 std)"
)
plt.legend()
plt.title(f"Ensemble Prediction Spread | ROI {roi+1}")
plt.tight_layout()
plt.savefig(f"{path}/ensemble_spread_ROI{roi+1}.png", dpi=300)
plt.close()

# =========================================================
# 2. Empirical diffusion spectrum (rank plot)
# =========================================================
D = st**2
D_sorted = np.sort(D)

plt.figure(figsize=(6,4))
plt.plot(D_sorted, lw=2)
plt.xlabel("Rank (sorted time points)")
plt.ylabel("Diffusion coefficient D")
plt.title(f"Empirical Diffusion Spectrum | ROI {roi+1}")
plt.tight_layout()
plt.savefig(f"{path}/diffusion_spectrum_ROI{roi+1}.png", dpi=300)
plt.close()

# =========================================================
# 3. Diffusion log-density (你已有)
# =========================================================
plt.figure(figsize=(6,4))
plt.hist(np.log(D + 1e-8), bins=50, density=True, alpha=0.8)
plt.xlabel("log Diffusion coefficient log D")
plt.ylabel("Density")
plt.title(f"Distribution of Diffusion Strength | ROI {roi+1}")
plt.tight_layout()
plt.savefig(f"{path}/diffusion_log_hist_ROI{roi+1}.png", dpi=300)
plt.close()

# =========================================================
# 4. ⭐ Diffusion CDF（强烈推荐，论文非常稳）
# =========================================================
logD = np.log(D + 1e-8)
logD_sorted = np.sort(logD)
cdf = np.arange(1, len(logD_sorted) + 1) / len(logD_sorted)

plt.figure(figsize=(6,4))
plt.plot(logD_sorted, cdf, lw=2)
plt.xlabel("log Diffusion coefficient log D")
plt.ylabel("CDF")
plt.title(f"CDF of Diffusion Strength | ROI {roi+1}")
plt.tight_layout()
plt.savefig(f"{path}/diffusion_cdf_ROI{roi+1}.png", dpi=300)
plt.close()

# =========================================================
# 5. ⭐ log–log rank plot（Diffusion 类型判别）
# =========================================================
rank = np.arange(1, len(D_sorted) + 1)

plt.figure(figsize=(6,4))
plt.loglog(rank, D_sorted[::-1], lw=2)
plt.xlabel("log Rank")
plt.ylabel("log Diffusion coefficient D")
plt.title(f"Log–Log Diffusion Rank Plot | ROI {roi+1}")
plt.tight_layout()
plt.savefig(f"{path}/diffusion_loglog_rank_ROI{roi+1}.png", dpi=300)
plt.close()

# =========================================================
# 6. ⭐ Aleatoric vs Epistemic diffusion 对比
# =========================================================
Da = sa**2
De = se**2

plt.figure(figsize=(6,5))
plt.scatter(Da, De, s=6, alpha=0.3)
plt.xlabel("Aleatoric diffusion $D_a$")
plt.ylabel("Epistemic diffusion $D_e$")
plt.title(f"Diffusion Decomposition | ROI {roi+1}")
plt.tight_layout()
plt.savefig(f"{path}/diffusion_alea_vs_epi_ROI{roi+1}.png", dpi=300)
plt.close()

# =========================================================
# 7. ⭐ Diffusion strength 随时间（结构感最强）
# =========================================================
plt.figure(figsize=(10,4))
plt.plot(D, label="Total diffusion D")
plt.plot(Da, "--", label="Aleatoric D")
plt.plot(De, "--", label="Epistemic D")
plt.xlabel("Time")
plt.ylabel("Diffusion coefficient")
plt.title(f"Time-varying Diffusion Strength | ROI {roi+1}")
plt.legend()
plt.tight_layout()
plt.savefig(f"{path}/diffusion_timeseries_ROI{roi+1}.png", dpi=300)
plt.close()

print("All diffusion visualizations saved.")
