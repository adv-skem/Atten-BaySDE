import numpy as np
import matplotlib.pyplot as plt

path = "04_vb_ensemble_NetFormer_SDE_REST1"

std_total = np.load(f"{path}/std_total.npy")  # (N, nvar)

roi = 0
var = std_total[:, roi] ** 2   # 用“方差”，不是 std

# -----------------------------
# 手动指定 bin 数（不做假设）
# -----------------------------
num_bins = 30

counts, bin_edges = np.histogram(var, bins=num_bins)

bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])

plt.figure(figsize=(7,4))
plt.bar(
    bin_centers,
    counts,
    width=(bin_edges[1] - bin_edges[0]),
    edgecolor="black",
    alpha=0.8
)

plt.xlabel("Variance (σ²)")
plt.ylabel("Count (number of time points)")
plt.title(f"Empirical Variance Histogram | ROI {roi+1}")
plt.tight_layout()
plt.savefig(f"{path}/variance_hist_count_ROI{roi+1}.png", dpi=300)
plt.close()


from scipy.stats import f
import numpy as np
import matplotlib.pyplot as plt

# empirical variance
var = std_total[:, roi]**2
var_sorted = np.sort(var)

# theoretical F quantiles (choose df only for visual reference)
df1, df2 = 5, 100
q = np.linspace(0.01, 0.99, len(var_sorted))
f_q = f.ppf(q, df1, df2)

plt.figure(figsize=(5,5))
plt.scatter(f_q, var_sorted, s=5)
plt.plot(f_q, f_q, 'r--')
plt.xlabel("F quantiles (reference only)")
plt.ylabel("Empirical variance quantiles")
plt.title("Q–Q comparison (visual reference, not a fit)")
plt.tight_layout()
plt.savefig(f"{path}/variance_qq_ROI{roi+1}.png", dpi=300)
plt.close()


import numpy as np
import matplotlib.pyplot as plt
from scipy import stats

# empirical variance
path = "04_vb_ensemble_NetFormer_SDE_REST1"
std_total = np.load(f"{path}/std_total.npy")

roi = 0
var = std_total[:, roi]**2
var_sorted = np.sort(var)

# quantile grid
q = np.linspace(0.01, 0.99, len(var_sorted))

# ---------- reference distributions ----------
refs = {}

# 1. Gamma (match mean & var)
mean, var_emp = var.mean(), var.var()
shape = mean**2 / var_emp
scale = var_emp / mean
refs["Gamma"] = stats.gamma.ppf(q, a=shape, scale=scale)

# 2. Lognormal (match log-mean & log-var)
logv = np.log(var)
mu_l, sigma_l = logv.mean(), logv.std()
refs["Lognormal"] = stats.lognorm.ppf(q, s=sigma_l, scale=np.exp(mu_l))

# 3. Inverse-Gamma (moment matched, if valid)
if var_emp < mean**2:
    alpha = 2 + mean**2 / (var_emp - mean**2)
    beta = mean * (alpha - 1)
    refs["Inv-Gamma"] = stats.invgamma.ppf(q, a=alpha, scale=beta)

# 4. Chi-square (scaled)
df = 2 * mean**2 / var_emp
scale_chi = var_emp / (2 * mean)
refs["Chi-square"] = stats.chi2.ppf(q, df=df) * scale_chi

# 5. Weibull (shape matched via percentiles)
c, loc, scale = stats.weibull_min.fit(var, floc=0)
refs["Weibull"] = stats.weibull_min.ppf(q, c, scale=scale)

# ---------- plot ----------
n = len(refs)
plt.figure(figsize=(4*n, 4))

for i, (name, ref_q) in enumerate(refs.items(), 1):
    plt.subplot(1, n, i)
    plt.scatter(ref_q, var_sorted, s=6, alpha=0.6)
    lim = [min(ref_q.min(), var_sorted.min()),
           max(ref_q.max(), var_sorted.max())]
    plt.plot(lim, lim, 'r--')
    plt.xlabel(f"{name} quantiles")
    plt.ylabel("Empirical variance quantiles")
    plt.title(name)

plt.tight_layout()
plt.savefig(f"{path}/qq_comparison_multiple_distributions_ROI{roi+1}.png", dpi=300)
plt.close()
