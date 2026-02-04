import os
import json
import glob
import scipy.io
import h5py
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
import matplotlib.pyplot as plt
import pandas as pd
from tqdm import tqdm
from Netformer import NetFormer










# ================== 可视化函数 ==================
def evaluate_and_visualize(model, dataloader, targets_test, save_dir, base_name, device):
    model.eval()
    preds = []
    with torch.no_grad():
        for inp_batch, _ in dataloader:
            inp_batch = inp_batch.to(device)
            pred, _, _, _, _ = model(inp_batch)
            preds.append(pred.cpu().numpy())
    preds = np.concatenate(preds, axis=0)

    y_true = targets_test.numpy()[:, :, 0]
    y_pred = preds[:, :, 0]

    # === 指标 ===
    r2 = r2_score(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true.flatten(), y_pred.flatten()))
    mae = mean_absolute_error(y_true.flatten(), y_pred.flatten())
    metrics = {"R2": r2, "RMSE": rmse, "MAE": mae}
    pd.DataFrame([metrics]).to_csv(f"{save_dir}/{base_name}_metrics.csv", index=False)

    # === 可视化 ===
    # 1. 散点图
    plt.figure(figsize=(5, 5))
    plt.scatter(y_true.flatten(), y_pred.flatten(), s=2, alpha=0.3)
    lims = [y_true.min(), y_true.max()]
    plt.plot(lims, lims, "r--")
    plt.xlabel("True")
    plt.ylabel("Predicted")
    plt.title(f"{base_name} True vs Pred (R2={r2:.3f})")
    plt.savefig(f"{save_dir}/{base_name}_scatter.png", dpi=300, bbox_inches="tight")
    plt.close()

    # 2. 残差分布
    residuals = y_pred.flatten() - y_true.flatten()
    plt.hist(residuals, bins=50, density=True, alpha=0.7)
    plt.xlabel("Residual")
    plt.ylabel("Density")
    plt.title(f"{base_name} Residual Distribution")
    plt.savefig(f"{save_dir}/{base_name}_residuals.png", dpi=300, bbox_inches="tight")
    plt.close()

    # 3. 时间序列对比
    # for var_id in range(min(5, y_true.shape[1])):
    #     plt.figure(figsize=(8, 3))
    #     plt.plot(y_true[:500, var_id], label="True")
    #     plt.plot(y_pred[:500, var_id], label="Pred", alpha=0.7)
    #     plt.legend()
    #     plt.title(f"{base_name} Variable {var_id} Time Series (500 steps)")
    #     plt.savefig(f"{save_dir}/{base_name}_var{var_id}_timeseries.png", dpi=300, bbox_inches="tight")
    #     plt.close()
    for var_id in range(min(5, y_true.shape[1])):
        plt.figure(figsize=(8, 3))
        plt.plot(y_true[-400:, var_id], label="True")
        plt.plot(y_pred[-400:, var_id], label="Pred", alpha=0.7)
        plt.legend()
        plt.title(f"{base_name} Variable {var_id} Time Series (last 400 steps)")
        plt.savefig(f"{save_dir}/{base_name}_var{var_id}_timeseries.png", dpi=300, bbox_inches="tight")
        plt.close()

    # 4. FC 差异
    true_fc = np.corrcoef(y_true.T)
    pred_fc = np.corrcoef(y_pred.T)
    diff_fc = true_fc - pred_fc
    vmax = np.max(np.abs(diff_fc))
    plt.figure(figsize=(6, 5))
    im = plt.imshow(diff_fc, cmap="seismic", vmin=-vmax, vmax=vmax)
    plt.colorbar(im, fraction=0.046, pad=0.04)
    plt.title(f"{base_name} FC Difference (True - Pred)")
    plt.savefig(f"{save_dir}/{base_name}_fc_diff.png", dpi=300, bbox_inches="tight")
    plt.close()

    return metrics


# ================== 训练函数 ==================
def train_and_evaluate(mat_file, config):
    save_dir = config["save_dir"]
    os.makedirs(save_dir, exist_ok=True)

    H = config["window_size"]
    train_split = config["train_split"]
    device = torch.device(config["device"])

    # ==== 读取 .mat 文件 ====
    try:
        data = scipy.io.loadmat(mat_file)
        i_tc = data["i_tc"]
    except NotImplementedError:
        with h5py.File(mat_file, "r") as f:
            i_tc = f["i_tc"][:]

    i_tc = np.array(i_tc, dtype=np.float32)
    nvar, T = i_tc.shape

    # ==== 标准化 ====
    i_tc_T = i_tc.T
    train_size = int(i_tc_T.shape[0] * train_split)
    scaler = StandardScaler()
    scaler.fit(i_tc_T[:train_size])
    i_tc_T = scaler.transform(i_tc_T)
    i_tc = i_tc_T.T.astype(np.float32)

    # ==== 滑动窗口 ====
    inputs = torch.from_numpy(np.stack([i_tc[:, t:t + H] for t in range(T - H)])).float()
    targets = torch.from_numpy(np.stack([i_tc[:, t + H] for t in range(T - H)])).float().unsqueeze(-1)

    total = targets.shape[0]
    train_size = int(total * train_split)
    inputs_train, targets_train = inputs[:train_size], targets[:train_size]
    inputs_test, targets_test = inputs[train_size:], targets[train_size:]

    train_dataset = TensorDataset(inputs_train, targets_train)
    test_dataset = TensorDataset(inputs_test, targets_test)

    for seed in config["seeds"]:
        torch.manual_seed(seed)

        train_dataloader = DataLoader(train_dataset, batch_size=config["batch_size"], shuffle=True)
        test_dataloader = DataLoader(test_dataset, batch_size=config["batch_size"], shuffle=False)

        model = NetFormer(nvar, H, nvar, use_LN=True,
                          mode=config["mode"], rk_order=config["rk_order"]).to(device)
        # model = MambaThenNetFormer(nvar=nvar,input_dim=H,emb_dim=nvar,
        #                            d_model=32,       # 可调
        #                            d_state=4,
        #                            d_conv=4,
        #                            expand=2,
        #                            use_LN=True,
        #                            mode=config["mode"],rk_order=config["rk_order"]).to(device)
        # criterion = nn.MSELoss()
        criterion = nn.SmoothL1Loss(beta=0.5)


        optimizer = optim.Adam(model.parameters(), lr=config["learning_rate"])

        train_losses, test_losses = [], []
        for epoch in tqdm(range(config["num_epochs"]), desc=f"Training seed {seed} on {os.path.basename(mat_file)}"):
            # === Train ===
            model.train()
            batch_losses = []
            for inp_batch, target_batch in train_dataloader:
                inp_batch, target_batch = inp_batch.to(device), target_batch.to(device)
                pred, _, _, _, _ = model(inp_batch)
                loss = criterion(pred, target_batch)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                batch_losses.append(loss.item())
            train_losses.append(np.mean(batch_losses))

            # === Eval ===
            model.eval()
            eval_losses = []
            with torch.no_grad():
                for inp_batch, target_batch in test_dataloader:
                    inp_batch, target_batch = inp_batch.to(device), target_batch.to(device)
                    pred, _, _, _, _ = model(inp_batch)
                    loss = criterion(pred, target_batch)
                    eval_losses.append(loss.item())
            test_losses.append(np.mean(eval_losses))

        # ==== 保存 loss 曲线 ====
        base_name = os.path.splitext(os.path.basename(mat_file))[0]
        plt.semilogy(train_losses, label="train")
        plt.semilogy(test_losses, label="test")
        plt.xlabel("# epochs")
        plt.ylabel("loss")
        plt.title(f"{base_name} seed {seed}")
        plt.legend()
        plt.savefig(f"{save_dir}/{base_name}_loss_seed{seed}.png", dpi=300, bbox_inches="tight")
        plt.close()

        df_losses = pd.DataFrame({"train_loss": train_losses, "test_loss": test_losses})
        df_losses.to_excel(f"{save_dir}/{base_name}_losses_seed{seed}.xlsx", index_label="epoch")

        # ==== 额外评估与可视化 ====
        evaluate_and_visualize(model, test_dataloader, targets_test, save_dir, base_name, device)


# ================== 主程序入口 ==================
if __name__ == "__main__":
    with open("./config.json", "r") as f:
        config = json.load(f)

    mat_files = glob.glob(os.path.join(config["data_dir"], "*.mat"))
    print(f"发现 {len(mat_files)} 个文件")
    for mat_file in mat_files:
        train_and_evaluate(mat_file, config)
