import scipy.io
import h5py
import numpy as np
import torch
import os
import matplotlib.pyplot as plt
import pandas as pd
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import r2_score
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm   # 进度条

# ==== 保存路径 ====
path = "./01_lr_Net_lin_REST1_initial"
os.makedirs(path, exist_ok=True)

H = 8   # 滑动窗口长度

# ==== 读取 .mat 文件 ====
filepath = "/work/home/scnwxs4bdd/users/shao_yuan/GZX/matfiles1/sub-209228_tc_fc_REST1_r200.mat"

try:
    data = scipy.io.loadmat(filepath)
    i_tc = data["i_tc"]
except NotImplementedError:
    with h5py.File(filepath, "r") as f:
        i_tc = f["i_tc"][:]

i_tc = np.array(i_tc, dtype=np.float32)   # (200, 2400)
print("原始 i_tc 范围:", np.min(i_tc), np.max(i_tc))   # 例如 [-60, 80]

# ==== StandardScaler (基于训练集拟合) ====
i_tc_T = i_tc.T   # 转换为 (T, nvar)，符合 sklearn 输入
train_size = int(i_tc_T.shape[0] * 0.8)

scaler = StandardScaler()
scaler.fit(i_tc_T[:train_size])   # 只用训练集拟合 mean/std

i_tc_T = scaler.transform(i_tc_T)   # 标准化全部数据
i_tc = i_tc_T.T.astype(np.float32)  # 转回 (nvar, T)

print("标准化后 i_tc 范围:", np.min(i_tc), np.max(i_tc))   # 大约 [-3, 3]

nvar, T = i_tc.shape

# ==== 构造滑动窗口输入输出 ====
inputs = torch.from_numpy(np.stack([
    i_tc[:, t:t+H] for t in range(T - H)
])).float()   # (samples, nvar, H)

targets = torch.from_numpy(np.stack([
    i_tc[:, t+H] for t in range(T - H)
])).float().unsqueeze(-1)   # (samples, nvar, 1)

print("inputs.shape:", inputs.shape)
print("targets.shape:", targets.shape)

# ==== Train/test split ====
total = targets.shape[0]
train_size = int(total * 0.8)

inputs_train = inputs[:train_size]
targets_train = targets[:train_size]
inputs_test = inputs[train_size:]
targets_test = targets[train_size:]

train_dataset = TensorDataset(inputs_train, targets_train)
test_dataset = TensorDataset(inputs_test, targets_test)

print("train set:", len(train_dataset), "test set:", len(test_dataset))

# ==== 定义模型 ====
class SingleHeadAttention(nn.Module):
    def __init__(self, nvar, input_dim, emb_dim, use_LN=False, proj_dim=None):
        super(SingleHeadAttention, self).__init__()
        self.input_dim = input_dim
        self.emb_dim = emb_dim
        self.nvar = nvar
        self.use_LN = use_LN
        if proj_dim is None:
            self.proj_dim = nvar
        else:
            self.proj_dim = proj_dim
        
        self.E = nn.Parameter(torch.randn(self.nvar, self.emb_dim))
        self.query_linear = nn.Linear(in_features=self.input_dim+self.emb_dim, out_features=self.proj_dim, bias=False)
        self.key_linear = nn.Linear(in_features=self.input_dim+self.emb_dim, out_features=self.proj_dim, bias=False)
        self.layer_norm1 = nn.LayerNorm(normalized_shape=self.input_dim+self.emb_dim)
        self.layer_norm2 = nn.LayerNorm(normalized_shape=self.input_dim)
        
    def forward(self, x):
        batch_size, nvar, input_dim = x.size()
        embedding_batch = self.E.unsqueeze(0).expand(batch_size, -1, -1)
        x_with_embedding = torch.cat((x, embedding_batch), -1)
        if self.use_LN:
            x_with_embedding = self.layer_norm1(x_with_embedding)

        queries = self.query_linear(x_with_embedding)
        keys = self.key_linear(x_with_embedding)
        attention_weights = torch.matmul(queries, keys.transpose(-2, -1))
        
        values = x_with_embedding[:, :, :input_dim]
        attended_values = torch.matmul(attention_weights, values) + values
        if self.use_LN:
            attended_values = self.layer_norm2(attended_values)
        
        return torch.unsqueeze(attended_values[:, :, -1], 2), attention_weights



class NetFormer(nn.Module):
    def __init__(self, nvar, input_dim, emb_dim, use_LN):
        super(NetFormer, self).__init__()
        self.attention = SingleHeadAttention(nvar, input_dim, emb_dim, use_LN)

    def forward(self, inputs):
        x = self.attention(inputs)[0]
        return x

# ==== Train/eval functions ====
def train(dataloader, model, criterion, optimizer, device):
    model.train()
    loss_all_batches = []
    for inp_batch, target_batch in dataloader:
        inp_batch = inp_batch.to(device)
        target_batch = target_batch.to(device)
        target_batch_pred = model(inp_batch)
        loss = criterion(target_batch_pred, target_batch)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        loss_all_batches.append(loss.item())
    return np.mean(loss_all_batches)

def evaluate(dataloader, model, criterion, device):
    model.eval()
    total_loss = 0.
    with torch.no_grad():
        for inp_batch, target_batch in dataloader:
            inp_batch = inp_batch.to(device)
            target_batch = target_batch.to(device)
            target_batch_pred = model(inp_batch)
            total_loss += criterion(target_batch_pred, target_batch).item()
    return total_loss / len(dataloader)

# ==== 训练 ====
torch.set_default_dtype(torch.float32)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

seeds = np.arange(1)
emb_dim = nvar
input_dim = H
num_epochs = 800 # 200

for seed in seeds:
    print('seed', seed)
    torch.manual_seed(seed)

    train_dataloader = DataLoader(train_dataset, batch_size=80, shuffle=True)
    test_dataloader = DataLoader(test_dataset, batch_size=80, shuffle=False)
    
    model = NetFormer(nvar, input_dim, emb_dim, use_LN=True).to(device)
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    
    train_losses = []
    test_losses = []
    
    for epoch in tqdm(range(num_epochs), desc=f"Training seed {seed}"):
        train_loss_epoch = train(train_dataloader, model, criterion, optimizer, device)
        test_loss_epoch = evaluate(test_dataloader, model, criterion, device)
        train_losses.append(train_loss_epoch)
        test_losses.append(test_loss_epoch)
    
    # ==== 保存 loss 曲线 ====
    plt.semilogy(train_losses, label='train')
    plt.semilogy(test_losses, label='test')
    plt.xlabel('# epochs')
    plt.ylabel('loss')
    plt.title(f'seed {seed}')
    plt.legend()
    plt.savefig(f'{path}/REST1_loss_curve_seed{seed}.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # ==== 保存 Excel ====
    df_losses = pd.DataFrame({'train_loss': train_losses, 'test_loss': test_losses})
    df_losses.to_excel(f"{path}/REST1_losses_seed{seed}.xlsx", index_label='epoch')
    
    # ==== 保存预测结果 ====
    with torch.no_grad():
        test_pred, test_attn = model.attention(inputs_test.to(device))
        test_pred = test_pred.cpu().numpy()
        test_attn = test_attn.cpu().numpy()
        print("R2 score:", r2_score(targets_test.numpy()[:,:,0], test_pred[:,:,0]))
        np.save(f"{path}/REST1_pred_seed{seed}.npy", test_pred)
        np.save(f"{path}/REST1_attn_seed{seed}.npy", test_attn)

        # ==== 保存前10个样本的注意力矩阵 ====
        num_to_save = min(10, test_attn.shape[0])  # 防止测试样本数不足10
        attn_first10 = test_attn[:num_to_save]     # shape (num_to_save, nvar, nvar)
        np.savez(f"{path}/REST1_attn_first10_seed{seed}.npz", attn=attn_first10)
        print(f"Saved first {num_to_save} attention matrices to REST1_attn_first10_seed{seed}.npz")

        # ==== 绘制平均注意力权重热力图 ====
        avg_attn = np.mean(test_attn, axis=0)   # (nvar, nvar)

        plt.figure(figsize=(8, 6))
        vmax = np.max(np.abs(avg_attn))
        im = plt.imshow(avg_attn, cmap="seismic", vmin=-vmax, vmax=vmax)
        plt.colorbar(im, fraction=0.046, pad=0.04)
        plt.title(f"Average Attention Heatmap (seed {seed})", fontsize=14)
        plt.xlabel("Key variables", fontsize=12)
        plt.ylabel("Query variables", fontsize=12)

        # 显示部分刻度，避免拥挤
        step = max(1, nvar // 10)
        plt.xticks(np.arange(0, nvar, step), np.arange(1, nvar+1, step), rotation=45, fontsize=8)
        plt.yticks(np.arange(0, nvar, step), np.arange(1, nvar+1, step), fontsize=8)

        # ==== 遮盖对角线 ====
        for i in range(nvar):
            plt.fill_between([i-0.5, i+0.5], i-0.5, i+0.5, color="lightgrey")

        plt.tight_layout()
        plt.savefig(f"{path}/REST1_attn_heatmap_seed{seed}.png", dpi=300, bbox_inches="tight")

        
                # ==== 绘制单个样本的注意力矩阵 ====
        sample_idx = 0
        sample_attn = test_attn[sample_idx]   # (nvar, nvar)

        plt.figure(figsize=(7, 6))
        vmax = np.max(np.abs(sample_attn))
        im = plt.imshow(sample_attn, cmap="seismic", vmin=-vmax, vmax=vmax)
        plt.colorbar(im, fraction=0.046, pad=0.04)
        plt.title(f"Attention Heatmap - Sample {sample_idx} (seed {seed})", fontsize=14)
        plt.xlabel("Key variables", fontsize=12)
        plt.ylabel("Query variables", fontsize=12)

        step = max(1, nvar // 10)
        plt.xticks(np.arange(0, nvar, step), np.arange(1, nvar+1, step), rotation=45, fontsize=8)
        plt.yticks(np.arange(0, nvar, step), np.arange(1, nvar+1, step), fontsize=8)

        # ==== 遮盖对角线 ====
        for i in range(nvar):
            plt.fill_between([i-0.5, i+0.5], i-0.5, i+0.5, color="lightgrey")

        plt.tight_layout()
        plt.savefig(f"{path}/REST1_attn_heatmap_sample{sample_idx}_seed{seed}.png", dpi=300, bbox_inches="tight")
        plt.close()
        # ==== 时间序列预测 vs 真实值（完整修正版）====

        # 转 numpy
        y_true = targets_test.cpu().numpy()[:, :, 0]   # (T_test, nvar)
        y_pred = test_pred[:, :, 0]                    # (T_test, nvar)

        # 时间轴
        T_test = y_true.shape[0]
        time_axis = np.arange(T_test)

        # ======================
        # 单个 ROI 时间序列
        # ======================
        roi_idx = 0

        plt.figure(figsize=(10, 4))
        plt.plot(y_true[-400:, roi_idx], label="Ground Truth")
        plt.plot(y_pred[-400:, roi_idx], label="Prediction", linestyle="--")

        plt.title(f"Prediction vs Ground Truth | ROI {roi_idx+1} | seed {seed}")
        plt.legend()
        plt.tight_layout()
        plt.savefig(f"{path}/REST1_timeseries_ROI{roi_idx+1}_seed{seed}.png", dpi=300, bbox_inches="tight")
        plt.close()


        # ======================
        # 多 ROI 子图
        # ======================
        roi_list = [0, 1, 2, 3]

        plt.figure(figsize=(10, 2.5 * len(roi_list)))
        
        for i, roi_idx in enumerate(roi_list):
            plt.subplot(len(roi_list), 1, i + 1)
            plt.plot(y_true[-400:, roi_idx], label="GT")
            plt.plot(y_pred[-400:, roi_idx], label="Pred", linestyle="--")
            plt.ylabel(f"ROI {roi_idx+1}")
        
            if i == 0:
                plt.title(f"Prediction vs Ground Truth (seed {seed})")
                plt.legend()
            if i == len(roi_list) - 1:
                plt.xlabel("Time index (last 400 steps)")
        
        plt.tight_layout()
        plt.savefig(f"{path}/REST1_timeseries_multiROI_seed{seed}.png", dpi=300, bbox_inches="tight")
        plt.close()
