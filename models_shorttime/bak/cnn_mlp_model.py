import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import matplotlib.pyplot as plt
import pandas as pd
import platform

# ============================================================
# 中文字体
# ============================================================
system = platform.system()
if system == 'Windows':
    plt.rcParams['font.sans-serif'] = ['SimHei']
elif system == 'Darwin':
    plt.rcParams['font.sans-serif'] = ['Arial Unicode MS']
else:
    plt.rcParams['font.sans-serif'] = ['Noto Serif SC']
plt.rcParams['axes.unicode_minus'] = False

#代码运行结果
# MAE  : MAE  : 1.9765 m
# ============================================================
# 配置
# ============================================================
CONFIG = {
    'npz_path': './preprocess/datas_cygnss/cygnss_dataset_20241225_20241231.npz',
    'test_ratio': 0.3,           # 测试集比例（7:3）
    'val_ratio': 0.1,            # 从训练+验证中划出10%作为验证集
    'batch_size': 256,
    'epochs': 200,
    'lr': 5e-4,
    'weight_decay': 1e-4,
    'dropout': 0.2,
    'patience': 30,
    'device': 'cuda' if torch.cuda.is_available() else 'cpu',
    'seed': 42,
}

def set_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

set_seed(CONFIG['seed'])


# ============================================================
# Dataset 类
# ============================================================
class CYGNSSDataset(Dataset):
    """
    CYGNSS 数据集：
    - DDM: (17, 11)
    - 标量特征: 13 维（已在 main() 中剔除了 sp_lon, sp_lat）
    - 标签: ssh_tide
    """
    def __init__(self, ddm, scalar, label, indices=None):
        self.ddm = ddm          # (N, 17, 11)
        self.scalar = scalar    # (N, 13)
        self.label = label      # (N,)

        # 维度校验
        assert self.scalar.shape[1] == 13, \
            f"标量特征维度应为13，实际为 {self.scalar.shape[1]}"
        assert self.ddm.shape[1:] == (17, 11), \
            f"DDM 形状应为 (17, 11)，实际为 {self.ddm.shape[1:]}"

        if indices is not None:
            self.ddm = self.ddm[indices]
            self.scalar = self.scalar[indices]
            self.label = self.label[indices]

    def __len__(self):
        return len(self.label)

    def __getitem__(self, idx):
        ddm = torch.tensor(self.ddm[idx], dtype=torch.float32).unsqueeze(0)  # (1, 17, 11)
        scalar = torch.tensor(self.scalar[idx], dtype=torch.float32)         # (13,)
        label = torch.tensor(self.label[idx], dtype=torch.float32)
        return ddm, scalar, label


# ============================================================
# 模型定义
# ============================================================
class CYGNSSNet(nn.Module):
    """
    CYGNSS 海面高反演 CNN 模型
    - DDM 分支: 3 层卷积
    - 标量分支: 2 层 MLP
    - 融合层: 拼接后回归
    """
    def __init__(self, scalar_dim=13, dropout=0.2):
        super().__init__()

        # ---- DDM 分支 ----
        # 输入: (1, 17, 11)
        self.ddm_branch = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),   # (32, 17, 11)
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),                               # (32, 8, 5)

            nn.Conv2d(32, 64, kernel_size=3, padding=1),  # (64, 8, 5)
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),                               # (64, 4, 2)

            nn.Conv2d(64, 128, kernel_size=3, padding=1), # (128, 4, 2)
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((2, 2))                   # (128, 2, 2)
        )

        # ---- 标量分支 ----
        self.scalar_branch = nn.Sequential(
            nn.Linear(scalar_dim, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),

            nn.Linear(64, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout)
        )

        # ---- 融合回归头 ----
        # DDM 输出: 128 * 2 * 2 = 512
        # 标量输出: 64
        # 拼接: 576
        self.regressor = nn.Sequential(
            nn.Linear(512 + 64, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),

            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),

            nn.Linear(128, 1)
        )

    def forward(self, ddm, scalar):
        ddm_feat = self.ddm_branch(ddm)              # (B, 128, 2, 2)
        ddm_feat = ddm_feat.flatten(1)                # (B, 512)

        scalar_feat = self.scalar_branch(scalar)      # (B, 64)

        fused = torch.cat([ddm_feat, scalar_feat], dim=1)  # (B, 576)
        out = self.regressor(fused)                   # (B, 1)
        return out.squeeze(-1)


# ============================================================
# 训练与评估函数
# ============================================================
def train_one_epoch(model, loader, optimizer, criterion, device):
    model.train()
    total_loss = 0.0
    for ddm, scalar, label in loader:
        ddm, scalar, label = ddm.to(device), scalar.to(device), label.to(device)
        optimizer.zero_grad()
        pred = model(ddm, scalar)
        loss = criterion(pred, label)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        total_loss += loss.item() * len(label)
    return total_loss / len(loader.dataset)


def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0
    preds, targets = [], []
    with torch.no_grad():
        for ddm, scalar, label in loader:
            ddm, scalar, label = ddm.to(device), scalar.to(device), label.to(device)
            pred = model(ddm, scalar)
            loss = criterion(pred, label)
            total_loss += loss.item() * len(label)
            preds.append(pred.cpu().numpy())
            targets.append(label.cpu().numpy())
    preds = np.concatenate(preds)
    targets = np.concatenate(targets)
    return total_loss / len(loader.dataset), preds, targets


# ============================================================
# 主流程
# ============================================================
def main():
    # ---- 1. 加载数据 ----
    data = np.load(CONFIG['npz_path'], allow_pickle=True)
    labels = data['label']
    scalars = data['scalar']
    ddms = data['ddm']

    # 剔除前两列 sp_lon, sp_lat，保留 13 维
    scalars_13 = scalars[:, 2:]
    print(f"DDM 形状:        {ddms.shape}")
    print(f"标量特征维度:    {scalars_13.shape[1]}")
    print(f"标签形状:        {labels.shape}")

    # ---- 2. 随机划分（7:3）----
    n_total = len(labels)
    indices = np.arange(n_total)
    rng = np.random.RandomState(CONFIG['seed'])
    rng.shuffle(indices)

    n_test = int(n_total * CONFIG['test_ratio'])
    test_idx = indices[:n_test]
    train_val_idx = indices[n_test:]

    n_val = int(len(train_val_idx) * CONFIG['val_ratio'])
    val_idx = train_val_idx[:n_val]
    train_idx = train_val_idx[n_val:]

    print(f"\n总样本数: {n_total}")
    print(f"训练集:   {len(train_idx)} ({len(train_idx)/n_total:.1%})")
    print(f"验证集:   {len(val_idx)} ({len(val_idx)/n_total:.1%})")
    print(f"测试集:   {len(test_idx)} ({len(test_idx)/n_total:.1%})")

    # ---- 3. 标准化（仅在训练集上fit）----
    scaler_scalar = StandardScaler()
    scaler_y = StandardScaler()

    scaler_scalar.fit(scalars_13[train_idx])
    scaler_y.fit(labels[train_idx].reshape(-1, 1))

    scalar_norm = scaler_scalar.transform(scalars_13).astype(np.float32)
    label_norm = scaler_y.transform(labels.reshape(-1, 1)).flatten().astype(np.float32)

    # ---- 4. 构建 Dataset ----
    train_dataset = CYGNSSDataset(ddms, scalar_norm, label_norm, indices=train_idx)
    val_dataset = CYGNSSDataset(ddms, scalar_norm, label_norm, indices=val_idx)
    test_dataset = CYGNSSDataset(ddms, scalar_norm, label_norm, indices=test_idx)

    train_loader = DataLoader(train_dataset, batch_size=CONFIG['batch_size'],
                              shuffle=True, num_workers=16, drop_last=True)
    val_loader = DataLoader(val_dataset, batch_size=CONFIG['batch_size'],
                            shuffle=False, num_workers=16)
    test_loader = DataLoader(test_dataset, batch_size=CONFIG['batch_size'],
                             shuffle=False, num_workers=16)

    # ---- 5. 构建模型 ----
    device = CONFIG['device']
    model = CYGNSSNet(scalar_dim=13, dropout=CONFIG['dropout']).to(device)
    print("\n模型结构：")
    print(model)

    # Huber损失：结合MSE和MAE的优点，对异常值更鲁棒
    criterion = nn.HuberLoss(delta=1.0)
    optimizer = torch.optim.Adam(model.parameters(), lr=CONFIG['lr'],
                                 weight_decay=CONFIG['weight_decay'])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=CONFIG['epochs'])

    # ---- 6. 训练 ----
    best_val_loss = float('inf')
    patience_counter = 0
    train_losses, val_losses = [], []

    print("\n开始训练 CNN（随机7:3划分）...")
    for epoch in range(1, CONFIG['epochs'] + 1):
        train_loss = train_one_epoch(model, train_loader, optimizer, criterion, device)
        val_loss, _, _ = evaluate(model, val_loader, criterion, device)
        scheduler.step()

        train_losses.append(train_loss)
        val_losses.append(val_loss)

        if epoch % 10 == 0 or epoch == 1:
            print(f"Epoch {epoch:3d} | 训练 MAE: {train_loss:.4f} | 验证 MAE: {val_loss:.4f}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            torch.save(model.state_dict(), 'best_cygnss_cnn.pth')
        else:
            patience_counter += 1
            if patience_counter >= CONFIG['patience']:
                print(f"早停于 Epoch {epoch}，最佳验证 MAE: {best_val_loss:.4f}")
                break

    # ---- 7. 测试 ----
    model.load_state_dict(torch.load('best_cygnss_cnn.pth'))
    _, preds_scaled, targets_scaled = evaluate(model, test_loader, criterion, device)

    preds = scaler_y.inverse_transform(preds_scaled.reshape(-1, 1)).flatten()
    targets = scaler_y.inverse_transform(targets_scaled.reshape(-1, 1)).flatten()

    mae = mean_absolute_error(targets, preds)
    rmse = np.sqrt(mean_squared_error(targets, preds))
    r2 = r2_score(targets, preds)

    print("\n" + "=" * 50)
    print("CYGNSS CNN 测试集结果（随机7:3划分）")
    print("=" * 50)
    print(f"MAE  : {mae:.4f} m")
    print(f"RMSE : {rmse:.4f} m")
    print(f"R²   : {r2:.4f}")
    print("=" * 50)

    # ---- 8. 绘图 ----
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    axes[0].plot(train_losses, label='训练 MAE')
    axes[0].plot(val_losses, label='验证 MAE')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('MAE (标准化尺度)')
    axes[0].set_title('训练与验证损失曲线')
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].scatter(targets, preds, s=1, alpha=0.3, c='steelblue')
    lims = [min(targets.min(), preds.min()), max(targets.max(), preds.max())]
    axes[1].plot(lims, lims, 'r--', linewidth=1.5, label='1:1 线')
    axes[1].set_xlabel('真实 SSH (m)')
    axes[1].set_ylabel('预测 SSH (m)')
    axes[1].set_title(f'预测 vs 真实（MAE={mae:.3f} m, R²={r2:.3f}）')
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    errors = preds - targets
    axes[2].hist(errors, bins=80, color='salmon', edgecolor='black', alpha=0.7)
    axes[2].axvline(0, color='red', linestyle='--', linewidth=1.5)
    axes[2].set_xlabel('预测误差 (m)')
    axes[2].set_ylabel('频数')
    axes[2].set_title(f'误差分布（均值={errors.mean():.3f}, std={errors.std():.3f}）')
    axes[2].grid(alpha=0.3)

    plt.tight_layout()
    # plt.savefig('cygnss_cnn_results.png', dpi=300, bbox_inches='tight')
    plt.show()

    # ---- 9. 保存预测结果 ----
    result_df = pd.DataFrame({
        'true_ssh': targets,
        'pred_ssh': preds,
        'error': errors
    })
    result_df.to_csv('cygnss_cnn_predictions.csv', index=False)
    print("\n预测结果已保存至 cygnss_cnn_predictions.csv")


if __name__ == '__main__':
    main()