import scipy.io
import h5py
import numpy as np
import os
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score
from sklearn.linear_model import Ridge

# ======================================================
# 基本设置
# ======================================================
path = "./01_VAR_REST1"
os.makedirs(path, exist_ok=True)

H = 8          # 滑动窗口长度
alpha = 1.0    # Ridge 正则强度（alpha=0 即 OLS）

# ======================================================
# 读取 .mat 文件
# ======================================================
filepath = "/work/home/scnwxs4bdd/users/shao_yuan/GZX/matfiles1/sub-209228_tc_fc_REST1_r200.mat"

try:
    data = scipy.io.loadmat(filepath)
    i_tc = data["i_tc"]
except NotImplementedError:
    with h5py.File(filepath, "r") as f:
        i_tc = f["i_tc"][:]

i_tc = np.array(i_tc, dtype=np.float32)   # (nvar, T)
nvar, T = i_tc.shape
print("Raw range:", i_tc.min(), i_tc.max())

# ======================================================
# StandardScaler（仅训练段）
# ======================================================
i_tc_T = i_tc.T
train_T = int(i_tc_T.shape[0] * 0.8)

scaler = StandardScaler()
scaler.fit(i_tc_T[:train_T])
i_tc_T = scaler.transform(i_tc_T)
i_tc = i_tc_T.T.astype(np.float32)

print("Standardized range:", i_tc.min(), i_tc.max())

# ======================================================
# 构造 VAR 设计矩阵
# ======================================================
X = []
Y = []

for t in range(T - H):
    X.append(i_tc[:, t:t+H].reshape(-1))   # (nvar*H,)
    Y.append(i_tc[:, t+H])                 # (nvar,)

X = np.stack(X)   # (samples, nvar*H)
Y = np.stack(Y)   # (samples, nvar)

print("X:", X.shape, "Y:", Y.shape)

# ======================================================
# Train / Test split
# ======================================================
total = X.shape[0]
train_size = int(total * 0.8)

X_train = X[:train_size]
Y_train = Y[:train_size]
X_test  = X[train_size:]
Y_test  = Y[train_size:]

print("Train:", X_train.shape[0], "Test:", X_test.shape[0])

# ======================================================
# VAR (Ridge) 拟合
# ======================================================
model = Ridge(alpha=alpha, fit_intercept=True)
model.fit(X_train, Y_train)

# ======================================================
# 测试预测 & R²
# ======================================================
Y_pred = model.predict(X_test)

print("VAR R2 score:", r2_score(Y_test, Y_pred))

np.save(f"{path}/pred.npy", Y_pred)

# ======================================================
# 时间序列对比（后 400 步）
# ======================================================
roi_list = [0, 1, 2, 3]

plt.figure(figsize=(10, 2.5 * len(roi_list)))

for i, roi in enumerate(roi_list):
    plt.subplot(len(roi_list), 1, i + 1)
    plt.plot(Y_test[-400:, roi], label="GT")
    plt.plot(Y_pred[-400:, roi], label="VAR", linestyle="--")
    plt.ylabel(f"ROI {roi+1}")
    if i == 0:
        plt.title("VAR Prediction vs Ground Truth (last 400 steps)")
        plt.legend()
    if i == len(roi_list) - 1:
        plt.xlabel("Time index")

plt.tight_layout()
plt.savefig(f"{path}/timeseries_last400.png", dpi=300)
plt.close()
