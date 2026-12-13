import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import matplotlib.pyplot as plt
import pandas as pd
import platform
import os
import warnings
warnings.filterwarnings('ignore')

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

# ============================================================
# 配置
# ============================================================
CONFIG = {
    'npz_path': '../datas_cygnss/cygnss_dataset_20241225_20241231.npz',
    'test_npz_path': '../datas_cygnss/cygnss_dataset_20250930_20250930.npz',
    'test_date': '2025/09/30',
    'test_ratio': 0.3,
    'val_ratio': 0.1,
    'batch_size': 256,
    'epochs': 200,
    'lr': 5e-4,
    'weight_decay': 1e-4,
    'dropout': 0.2,
    'patience': 30,
    'device': 'cuda' if torch.cuda.is_available() else 'cpu',
    'seed': 42,
    'model_type': 'se_res',   # 'baseline' / 'feature_attention' / 'se' / 'se_res'
}

def set_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

set_seed(CONFIG['seed'])


# ============================================================
# 模型定义（保持不变）
# ============================================================
class BaselineMLP(nn.Module):
    def __init__(self, input_dim=13, dropout=0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.BatchNorm1d(128), nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(128, 128),
            nn.BatchNorm1d(128), nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(128, 64),
            nn.BatchNorm1d(64), nn.ReLU(inplace=True),
            nn.Linear(64, 1)
        )
    def forward(self, x):
        return self.net(x).squeeze(-1)


class FeatureAttentionMLP(nn.Module):
    def __init__(self, input_dim=13, dropout=0.2):
        super().__init__()
        self.feature_attention = nn.Sequential(
            nn.Linear(input_dim, input_dim),
            nn.Sigmoid()
        )
        self.net = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.BatchNorm1d(128), nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(128, 128),
            nn.BatchNorm1d(128), nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(128, 64),
            nn.BatchNorm1d(64), nn.ReLU(inplace=True),
            nn.Linear(64, 1)
        )
    def forward(self, x):
        weights = self.feature_attention(x)
        return self.net(x * weights).squeeze(-1)


class SEBlock(nn.Module):
    def __init__(self, channels, reduction=4):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(channels, channels // reduction),
            nn.ReLU(inplace=True),
            nn.Linear(channels // reduction, channels),
            nn.Sigmoid()
        )
    def forward(self, x):
        return x * self.fc(x)


class SEResBlock(nn.Module):
    def __init__(self, in_dim, out_dim, reduction=4, dropout=0.2):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(in_dim, out_dim),
            nn.BatchNorm1d(out_dim), nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(out_dim, out_dim),
            nn.BatchNorm1d(out_dim)
        )
        self.se = SEBlock(out_dim, reduction)
        if in_dim != out_dim:
            self.shortcut = nn.Sequential(
                nn.Linear(in_dim, out_dim),
                nn.BatchNorm1d(out_dim)
            )
        else:
            self.shortcut = nn.Identity()
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        residual = self.shortcut(x)
        out = self.fc(x)
        out = self.se(out)
        return self.relu(out + residual)


class SE_MLP(nn.Module):
    def __init__(self, input_dim=13, dropout=0.2):
        super().__init__()
        self.fc1 = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.BatchNorm1d(128), nn.ReLU(inplace=True)
        )
        self.se1 = SEBlock(128)
        self.fc2 = nn.Sequential(
            nn.Linear(128, 128),
            nn.BatchNorm1d(128), nn.ReLU(inplace=True),
            nn.Dropout(dropout)
        )
        self.se2 = SEBlock(128)
        self.fc3 = nn.Sequential(
            nn.Linear(128, 64),
            nn.BatchNorm1d(64), nn.ReLU(inplace=True),
            nn.Linear(64, 1)
        )
    def forward(self, x):
        x = self.fc1(x)
        x = self.se1(x)
        x = self.fc2(x)
        x = self.se2(x)
        return self.fc3(x).squeeze(-1)


class SEResMLP(nn.Module):
    def __init__(self, input_dim=13, dropout=0.2, reduction=4):
        super().__init__()
        self.block1 = SEResBlock(input_dim, 128, reduction, dropout)
        self.block2 = SEResBlock(128, 128, reduction, dropout)
        self.block3 = SEResBlock(128, 128, reduction, dropout)
        self.head = nn.Sequential(
            nn.Linear(128, 64),
            nn.BatchNorm1d(64), nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(64, 1)
        )
    def forward(self, x):
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        return self.head(x).squeeze(-1)


# ============================================================
# Dataset
# ============================================================
class ScalarDataset(Dataset):
    def __init__(self, features, label, indices=None):
        self.features = features
        self.label = label
        if indices is not None:
            self.features = self.features[indices]
            self.label = self.label[indices]

    def __len__(self):
        return len(self.label)

    def __getitem__(self, idx):
        return (torch.tensor(self.features[idx], dtype=torch.float32),
                torch.tensor(self.label[idx], dtype=torch.float32))


# ============================================================
# 训练与评估
# ============================================================
def train_one_epoch(model, loader, optimizer, criterion, device):
    model.train()
    total_loss = 0.0
    for feat, label in loader:
        feat, label = feat.to(device), label.to(device)
        optimizer.zero_grad()
        pred = model(feat)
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
        for feat, label in loader:
            feat, label = feat.to(device), label.to(device)
            pred = model(feat)
            loss = criterion(pred, label)
            total_loss += loss.item() * len(label)
            preds.append(pred.cpu().numpy())
            targets.append(label.cpu().numpy())
    return (total_loss / len(loader.dataset),
            np.concatenate(preds), np.concatenate(targets))


# ============================================================
# 在指定日期上评估泛化能力
# ============================================================
def evaluate_on_date(npz_path, target_date, model, scaler_X, scaler_y,
                     device, tag=''):
    print("\n" + "=" * 60)
    print(f"在 {target_date} 上验证（数据源: {os.path.basename(npz_path)}）")
    print("=" * 60)

    data = np.load(npz_path, allow_pickle=True)
    labels_all = data['label']
    scalars_all = data['scalar']
    times_all = data['time']

    print(f"数据集总样本数: {len(labels_all)}")

    # 统一日期格式
    time_dates = np.array([str(t)[:10] for t in times_all])
    target_date_norm = target_date

    mask = time_dates == target_date_norm
    if not np.any(mask):
        print(f"警告：未找到日期 {target_date_norm}")
        print(f"可用日期: {sorted(np.unique(time_dates))}")
        return None

    labels = labels_all[mask]
    scalars = scalars_all[mask]

    print(f"筛选出的样本数: {len(labels)}")
    print(f"标签范围: [{labels.min():.3f}, {labels.max():.3f}] m")
    print(f"标签均值: {labels.mean():.3f} m, 标准差: {labels.std():.3f} m")

    # 特征和标签标准化（使用训练集的 scaler）
    features = scalars[:, 2:]   # 与训练一致，剔除 sp_lon, sp_lat
    features_norm = scaler_X.transform(features).astype(np.float32)
    labels_norm = scaler_y.transform(labels.reshape(-1, 1)).flatten().astype(np.float32)

    ds = ScalarDataset(features_norm, labels_norm)
    loader = DataLoader(ds, batch_size=CONFIG['batch_size'],
                        shuffle=False, num_workers=8)

    model.eval()
    preds_scaled, targets_scaled = [], []
    with torch.no_grad():
        for feat, label in loader:
            feat = feat.to(device)
            pred = model(feat)
            preds_scaled.append(pred.cpu().numpy())
            targets_scaled.append(label.numpy())

    preds_scaled = np.concatenate(preds_scaled)
    targets_scaled = np.concatenate(targets_scaled)

    preds = scaler_y.inverse_transform(preds_scaled.reshape(-1, 1)).flatten()
    targets = scaler_y.inverse_transform(targets_scaled.reshape(-1, 1)).flatten()

    mae = mean_absolute_error(targets, preds)
    rmse = np.sqrt(mean_squared_error(targets, preds))
    r2 = r2_score(targets, preds)
    errors = preds - targets

    print(f"\n结果（{tag}）:")
    print(f"  MAE  : {mae:.4f} m")
    print(f"  RMSE : {rmse:.4f} m")
    print(f"  R²   : {r2:.4f}")
    print(f"  预测均值: {preds.mean():.3f} m, 预测标准差: {preds.std():.3f} m")
    print(f"  误差均值: {errors.mean():.3f} m, 误差标准差: {errors.std():.3f} m")

    # 绘图
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    axes[0].scatter(targets, preds, s=1, alpha=0.3, c='steelblue')
    lims = [min(targets.min(), preds.min()), max(targets.max(), preds.max())]
    axes[0].plot(lims, lims, 'r--', linewidth=1.5, label='1:1 线')
    axes[0].set_xlabel('真实 SSH (m)')
    axes[0].set_ylabel('预测 SSH (m)')
    axes[0].set_title(f'{tag}\nMAE={mae:.3f} m, R²={r2:.3f}')
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].hist(errors, bins=80, color='salmon', edgecolor='black', alpha=0.7)
    axes[1].axvline(0, color='red', linestyle='--', linewidth=1.5)
    axes[1].set_xlabel('预测误差 (m)')
    axes[1].set_ylabel('频数')
    axes[1].set_title(f'{tag}\n误差分布（均值={errors.mean():.3f}, std={errors.std():.3f}）')
    axes[1].grid(alpha=0.3)

    axes[2].plot(errors, linewidth=0.5, alpha=0.7, c='steelblue')
    axes[2].axhline(0, color='red', linestyle='--', linewidth=1.0)
    axes[2].set_xlabel('样本序号')
    axes[2].set_ylabel('预测误差 (m)')
    axes[2].set_title(f'{tag}\n误差随样本变化')
    axes[2].grid(alpha=0.3)

    plt.tight_layout()
    fig_path = f'generalization_{tag}_{target_date_norm.replace("-", "")}.png'
    # plt.savefig(fig_path, dpi=300, bbox_inches='tight')
    plt.show()
    # print(f"  结果图已保存至: {fig_path}")

    return {'mae': mae, 'rmse': rmse, 'r2': r2, 'n': len(labels)}


# ============================================================
# 主流程
# ============================================================
def main():
    device = CONFIG['device']

    # ---- 加载训练数据 ----
    data = np.load(CONFIG['npz_path'], allow_pickle=True)
    labels = data['label']
    scalars = data['scalar']
    scalars_13 = scalars[:, 2:]   # 剔除 sp_lon, sp_lat

    print(f"训练集特征维度: {scalars_13.shape[1]}")

    # ---- 随机划分 ----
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

    print(f"训练集: {len(train_idx)}, 验证集: {len(val_idx)}, 测试集: {len(test_idx)}")

    # ---- 标准化 ----
    scaler_X = StandardScaler()
    scaler_y = StandardScaler()
    scaler_X.fit(scalars_13[train_idx])
    scaler_y.fit(labels[train_idx].reshape(-1, 1))

    features_norm = scaler_X.transform(scalars_13).astype(np.float32)
    label_norm = scaler_y.transform(labels.reshape(-1, 1)).flatten().astype(np.float32)

    # ---- DataLoader ----
    train_loader = DataLoader(ScalarDataset(features_norm, label_norm, train_idx),
                              batch_size=CONFIG['batch_size'], shuffle=True,
                              num_workers=16, drop_last=True)
    val_loader = DataLoader(ScalarDataset(features_norm, label_norm, val_idx),
                            batch_size=CONFIG['batch_size'], shuffle=False, num_workers=16)
    test_loader = DataLoader(ScalarDataset(features_norm, label_norm, test_idx),
                             batch_size=CONFIG['batch_size'], shuffle=False, num_workers=16)

    # ---- 选择模型 ----
    if CONFIG['model_type'] == 'baseline':
        model = BaselineMLP(13, CONFIG['dropout']).to(device)
        print("\n使用模型: BaselineMLP")
    elif CONFIG['model_type'] == 'feature_attention':
        model = FeatureAttentionMLP(13, CONFIG['dropout']).to(device)
        print("\n使用模型: FeatureAttentionMLP")
    elif CONFIG['model_type'] == 'se':
        model = SE_MLP(13, CONFIG['dropout']).to(device)
        print("\n使用模型: SE_MLP")
    else:
        model = SEResMLP(13, CONFIG['dropout'], reduction=4).to(device)
        print("\n使用模型: SEResMLP（残差 + SE）")

    print(model)

    criterion = nn.HuberLoss(delta=1.0)
    optimizer = torch.optim.Adam(model.parameters(), lr=CONFIG['lr'],
                                 weight_decay=CONFIG['weight_decay'])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=CONFIG['epochs'])

    # ---- 训练 ----
    best_val_loss = float('inf')
    patience_counter = 0
    train_losses, val_losses = [], []

    # for epoch in range(1, CONFIG['epochs'] + 1):
    #     train_loss = train_one_epoch(model, train_loader, optimizer, criterion, device)
    #     val_loss, _, _ = evaluate(model, val_loader, criterion, device)
    #     scheduler.step()
    #
    #     train_losses.append(train_loss)
    #     val_losses.append(val_loss)
    #
    #     if epoch % 10 == 0 or epoch == 1:
    #         print(f"Epoch {epoch:3d} | 训练 MAE: {train_loss:.4f} | 验证 MAE: {val_loss:.4f}")
    #
    #     if val_loss < best_val_loss:
    #         best_val_loss = val_loss
    #         patience_counter = 0
    #         torch.save(model.state_dict(), '../weights/best_model.pth')
    #     else:
    #         patience_counter += 1
    #         if patience_counter >= CONFIG['patience']:
    #             print(f"早停于 Epoch {epoch}")
    #             break

    # ---- 训练集内部测试集评估 ----
    model.load_state_dict(torch.load('../weights/best_model.pth'))
    _, preds_scaled, targets_scaled = evaluate(model, test_loader, criterion, device)

    preds = scaler_y.inverse_transform(preds_scaled.reshape(-1, 1)).flatten()
    targets = scaler_y.inverse_transform(targets_scaled.reshape(-1, 1)).flatten()

    mae_train = mean_absolute_error(targets, preds)
    rmse_train = np.sqrt(mean_squared_error(targets, preds))
    r2_train = r2_score(targets, preds)

    print("\n" + "=" * 50)
    print(f"训练集内部测试集结果（{CONFIG['model_type']}）")
    print("=" * 50)
    print(f"MAE  : {mae_train:.4f} m")
    print(f"RMSE : {rmse_train:.4f} m")
    print(f"R²   : {r2_train:.4f}")
    print("=" * 50)

    # ============================================================
    # 泛化验证：在 cygnss_dataset_20250930_20250930.npz 的 '2025/09/30' 上
    # ============================================================
    result = evaluate_on_date(
        CONFIG['test_npz_path'],
        CONFIG['test_date'],
        model, scaler_X, scaler_y, device,
        tag='泛化测试'
    )

    # ---- 汇总 ----
    print("\n" + "#" * 80)
    print("# 泛化能力汇总")
    print("#" * 80)
    print(f"{'数据集/日期':<40} {'样本数':<10} {'MAE (m)':<12} {'RMSE (m)':<12} {'R²':<10}")
    print("-" * 90)
    print(f"{'训练集内部测试集':<40} {'-':<10} {mae_train:<12.4f} {rmse_train:<12.4f} {r2_train:<10.4f}")
    if result:
        print(f"{'2025/09/30（泛化测试）':<40} {result['n']:<10} {result['mae']:<12.4f} {result['rmse']:<12.4f} {result['r2']:<10.4f}")
    print("#" * 80)


if __name__ == '__main__':
    main()