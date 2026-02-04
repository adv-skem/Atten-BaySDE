import numpy as np
import matplotlib.pyplot as plt

path = "04_vb_ensemble_NetFormer_SDE_REST1"

mean = np.load(f"{path}/mean_pred.npy")      # (N, nvar)
std_epi = np.load(f"{path}/std_epi.npy")     # (N, nvar)

roi = 0
T_plot = 400

mu = mean[-T_plot:, roi]
se = std_epi[-T_plot:, roi]
t = np.arange(T_plot)

plt.figure(figsize=(10,4))
plt.plot(mu, color="black", label="Ensemble mean")

# epistemic envelope ≈ ensemble spread
plt.fill_between(
    t, mu - 2*se, mu + 2*se,
    alpha=0.4, color="orange",
    label="Ensemble disagreement (epistemic)"
)

plt.legend()
plt.title(f"Ensemble Prediction Spread | ROI {roi+1}")
plt.tight_layout()
plt.savefig(f"{path}/ensemble_spread_ROI{roi+1}.png", dpi=300)
plt.close()


import numpy as np
import matplotlib.pyplot as plt

path = "04_vb_ensemble_NetFormer_SDE_REST1"

std_total = np.load(f"{path}/std_total.npy")  # (N,nvar)

roi = 0
D = std_total[:, roi] ** 2   # diffusion coefficient ~ variance

# 排序（经验分布）
D_sorted = np.sort(D)

plt.figure(figsize=(6,4))
plt.plot(D_sorted, lw=2)
plt.xlabel("Rank (sorted time points)")
plt.ylabel("Diffusion coefficient D")
plt.title(f"Empirical Diffusion Spectrum | ROI {roi+1}")
plt.tight_layout()
plt.savefig(f"{path}/diffusion_spectrum_ROI{roi+1}.png", dpi=300)
plt.close()

plt.figure(figsize=(6,4))
plt.hist(
    np.log(D + 1e-8),
    bins=50,
    density=True,
    alpha=0.8
)
plt.xlabel("log Diffusion coefficient log D")
plt.ylabel("Density")
plt.title(f"Distribution of Diffusion Strength | ROI {roi+1}")
plt.tight_layout()
plt.savefig(f"{path}/diffusion_log_hist_ROI{roi+1}.png", dpi=300)
plt.close()
