import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import matplotlib.pyplot as plt
import platform
import joblib
import os
import gc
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
    # 两个训练数据集
    'train_npz_list': [
        '../datas_cygnss/cygnss_dataset_20230820_20240803.npz',
        '../datas_cygnss/cygnss_dataset_20241218_20241231.npz',
    ],
    # 测试数据集
    'test_npz': '../datas_cygnss/cygnss_dataset_20240925_20250930.npz',
    'test_date': '2025/09/30',
    # 输出文件
    'model_path': '../weights/best_seresmlp_15feat_dual_train.pth',
    'scaler_X_path': 'scaler_X_seres_dual_train.pkl',
    'scaler_y_path': 'scaler_y_seres_dual_train.pkl',
    # 15个特征（索引 2~16）
    'feature_idx': list(range(2, 17)),
    'feature_names': [
        'sp_delay', 'peak_bin_delay_row',
        'dopp_col', 'peak_bin_dopp_col',
        'ddm_snr',
        'sp_inc_angle', 'sp_rx_gain',
        'tx_sp_range', 'rx_sp_range',
        'Tx', 'Ty', 'Tz',
        'Rx', 'Ry', 'Rz'
    ],
    'test_ratio': 0.3,
    'val_ratio': 0.1,
    'batch_size': 512,
    'epochs': 500,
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
# 模型定义：SEResMLP（残差 + SE 注意力）
# ============================================================
class SEBlock(nn.Module):
    def __init__(self, channels, reduction=4):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(channels, channels // reduction),
            nn.ReLU(inplace=False),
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
            nn.BatchNorm1d(out_dim), nn.ReLU(inplace=False),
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
        self.relu = nn.ReLU(inplace=False)

    def forward(self, x):
        residual = self.shortcut(x)
        out = self.fc(x)
        out = self.se(out)
        return self.relu(out + residual)


class SEResMLP(nn.Module):
    def __init__(self, input_dim=15, dropout=0.2, reduction=4):
        super().__init__()
        self.block1 = SEResBlock(input_dim, 128, reduction, dropout)
        self.block2 = SEResBlock(128, 128, reduction, dropout)
        self.block3 = SEResBlock(128, 128, reduction, dropout)
        self.head = nn.Sequential(
            nn.Linear(128, 64),
            nn.BatchNorm1d(64), nn.ReLU(inplace=False),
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
# 训练与评估函数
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

    # 特征和标签都标准化
    features = scalars[:, CONFIG['feature_idx']]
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

    # 统一反标准化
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
    fig_path = f'generalization_seres_dual_{tag}_{target_date_norm.replace("-", "")}.png'
    plt.savefig(fig_path, dpi=300, bbox_inches='tight')
    plt.show()
    print(f"  结果图已保存至: {fig_path}")

    return {'mae': mae, 'rmse': rmse, 'r2': r2, 'n': len(labels)}


# ============================================================
# 主流程
# ============================================================
def main():
    device = CONFIG['device']

    # ============================================================
    # 步骤 1：加载并合并两个训练数据集
    # ============================================================
    print("=" * 60)
    print("步骤 1：加载并合并两个训练数据集")
    print("=" * 60)

    labels_list = []
    scalars_15_list = []
    times_list = []

    for npz_path in CONFIG['train_npz_list']:
        print(f"\n加载: {npz_path}")
        data = np.load(npz_path, allow_pickle=True)
        labels_i = data['label']
        scalars_i = data['scalar']
        times_i = data['time']

        print(f"  样本数: {len(labels_i)}")

        # 只保留 15 维特征
        scalars_15_i = scalars_i[:, CONFIG['feature_idx']]

        labels_list.append(labels_i)
        scalars_15_list.append(scalars_15_i)
        times_list.append(times_i)

        del data, scalars_i
        gc.collect()

    # 合并
    labels = np.concatenate(labels_list, axis=0)
    scalars_15 = np.concatenate(scalars_15_list, axis=0)
    times = np.concatenate(times_list, axis=0)

    print(f"\n合并后总样本数: {len(labels)}")
    print(f"标量特征维度: {scalars_15.shape[1]}")

    del labels_list, scalars_15_list, times_list
    gc.collect()

    # 日期分布统计
    time_dates = np.array([str(t)[:10] for t in times])
    unique_dates, counts = np.unique(time_dates, return_counts=True)
    print(f"\n合并后包含 {len(unique_dates)} 个日期")
    print("前5个和后5个日期:")
    for d, c in list(zip(unique_dates, counts))[:5]:
        print(f"  {d}: {c}")
    print("  ...")
    for d, c in list(zip(unique_dates, counts))[-5:]:
        print(f"  {d}: {c}")

    # ============================================================
    # 步骤 2：随机划分
    # ============================================================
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

    print(f"\n训练集: {len(train_idx)} ({len(train_idx)/n_total:.1%})")
    print(f"验证集: {len(val_idx)} ({len(val_idx)/n_total:.1%})")
    print(f"测试集: {len(test_idx)} ({len(test_idx)/n_total:.1%})")

    # ============================================================
    # 步骤 3：标准化 + 保存 scaler
    # ============================================================
    scaler_X = StandardScaler()
    scaler_y = StandardScaler()
    scaler_X.fit(scalars_15[train_idx])
    scaler_y.fit(labels[train_idx].reshape(-1, 1))

    features_norm = scaler_X.transform(scalars_15).astype(np.float32)
    label_norm = scaler_y.transform(labels.reshape(-1, 1)).flatten().astype(np.float32)

    joblib.dump(scaler_X, CONFIG['scaler_X_path'])
    joblib.dump(scaler_y, CONFIG['scaler_y_path'])
    print(f"\n标准化参数已保存: {CONFIG['scaler_X_path']}, {CONFIG['scaler_y_path']}")

    # ============================================================
    # 步骤 4：DataLoader
    # ============================================================
    train_dataset = ScalarDataset(features_norm, label_norm, indices=train_idx)
    val_dataset = ScalarDataset(features_norm, label_norm, indices=val_idx)
    test_dataset = ScalarDataset(features_norm, label_norm, indices=test_idx)

    train_loader = DataLoader(train_dataset, batch_size=CONFIG['batch_size'],
                              shuffle=True, num_workers=16, drop_last=True)
    val_loader = DataLoader(val_dataset, batch_size=CONFIG['batch_size'],
                            shuffle=False, num_workers=16)
    test_loader = DataLoader(test_dataset, batch_size=CONFIG['batch_size'],
                             shuffle=False, num_workers=16)

    # ============================================================
    # 步骤 5：训练 SEResMLP
    # ============================================================
    model = SEResMLP(input_dim=15, dropout=CONFIG['dropout'], reduction=4).to(device)
    print("\n模型结构：")
    print(model)

    criterion = nn.HuberLoss(delta=1.0)
    optimizer = torch.optim.Adam(model.parameters(), lr=CONFIG['lr'],
                                 weight_decay=CONFIG['weight_decay'])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=CONFIG['epochs'])

    best_val_loss = float('inf')
    patience_counter = 0
    train_losses, val_losses = [], []

    print("\n开始训练 SEResMLP（双数据集联合训练，15维特征）...")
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
            torch.save(model.state_dict(), CONFIG['model_path'])
        else:
            patience_counter += 1
            if patience_counter >= CONFIG['patience']:
                print(f"早停于 Epoch {epoch}，最佳验证 MAE: {best_val_loss:.4f}")
                break

    model.load_state_dict(torch.load(CONFIG['model_path'], map_location=device))
    print(f"\n模型已保存: {CONFIG['model_path']}")

    # ============================================================
    # 步骤 6：训练集内部测试集评估
    # ============================================================
    _, preds_scaled, targets_scaled = evaluate(model, test_loader, criterion, device)
    preds = scaler_y.inverse_transform(preds_scaled.reshape(-1, 1)).flatten()
    targets = scaler_y.inverse_transform(targets_scaled.reshape(-1, 1)).flatten()

    mae_train = mean_absolute_error(targets, preds)
    rmse_train = np.sqrt(mean_squared_error(targets, preds))
    r2_train = r2_score(targets, preds)

    print("\n" + "=" * 50)
    print("SEResMLP 训练数据集内部测试集结果（双数据集，随机划分，7:3）")
    print("=" * 50)
    print(f"MAE  : {mae_train:.4f} m")
    print(f"RMSE : {rmse_train:.4f} m")
    print(f"R²   : {r2_train:.4f}")
    print("=" * 50)

    # 释放内存
    del labels, scalars_15, features_norm, label_norm, times
    gc.collect()

    # ============================================================
    # 步骤 7：在 2025-09-30 上验证泛化能力
    # ============================================================
    result = evaluate_on_date(
        CONFIG['test_npz'],
        CONFIG['test_date'],
        model, scaler_X, scaler_y, device,
        tag='20250930_泛化测试'
    )

    # ============================================================
    # 步骤 8：汇总
    # ============================================================
    print("\n" + "#" * 80)
    print("# SEResMLP（双数据集联合训练）泛化能力汇总")
    print("#" * 80)
    print(f"{'数据集/日期':<40} {'样本数':<10} {'MAE (m)':<12} {'RMSE (m)':<12} {'R²':<10}")
    print("-" * 90)
    print(f"{'训练集内部测试集（随机划分）':<40} {'-':<10} {mae_train:<12.4f} {rmse_train:<12.4f} {r2_train:<10.4f}")
    if result:
        print(f"{'2025-09-30（泛化测试）':<40} {result['n']:<10} {result['mae']:<12.4f} {result['rmse']:<12.4f} {result['r2']:<10.4f}")
    print("#" * 80)


if __name__ == '__main__':
    main()