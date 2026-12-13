import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import KFold
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import matplotlib.pyplot as plt
import platform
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
# 配置（保持13维输入，模型不变）
# ============================================================
CONFIG = {
    'npz_path': '../datas_cygnss/cygnss_dataset_20241225_20241231.npz',
    'test_npz_path': '../datas_cygnss/cygnss_dataset_20250930_20250930.npz',
    'test_date': '2025/09/30',
    'n_folds': 5,
    'val_ratio': 0.1,          # 每折从训练部分再划10%做验证
    'batch_size': 256,
    'epochs': 200,
    'lr': 5e-4,
    'weight_decay': 1e-4,
    'dropout': 0.2,
    'patience': 30,
    'device': 'cuda' if torch.cuda.is_available() else 'cpu',
    'seed': 42,
    'model_type': 'se_res',
}

def set_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

set_seed(CONFIG['seed'])


# ============================================================
# 模型定义（完全保持不变）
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


def build_model(model_type, input_dim=13, dropout=0.2):
    if model_type == 'baseline':
        return BaselineMLP(input_dim, dropout)
    elif model_type == 'feature_attention':
        return FeatureAttentionMLP(input_dim, dropout)
    elif model_type == 'se':
        return SE_MLP(input_dim, dropout)
    else:
        return SEResMLP(input_dim, dropout, reduction=4)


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
# 单折训练
# ============================================================
def train_single_fold(fold, train_idx, val_idx, test_idx,
                      scalars_13, labels, config, device):
    print(f"\n{'=' * 60}")
    print(f"Fold {fold + 1} / {config['n_folds']}")
    print(f"  训练集: {len(train_idx)}, 验证集: {len(val_idx)}, 测试集: {len(test_idx)}")
    print(f"{'=' * 60}")

    # 每折独立标准化
    scaler_X = StandardScaler()
    scaler_y = StandardScaler()
    scaler_X.fit(scalars_13[train_idx])
    scaler_y.fit(labels[train_idx].reshape(-1, 1))

    features_norm = scaler_X.transform(scalars_13).astype(np.float32)
    label_norm = scaler_y.transform(labels.reshape(-1, 1)).flatten().astype(np.float32)

    train_loader = DataLoader(ScalarDataset(features_norm, label_norm, train_idx),
                              batch_size=config['batch_size'], shuffle=True,
                              num_workers=8, drop_last=True)
    val_loader = DataLoader(ScalarDataset(features_norm, label_norm, val_idx),
                            batch_size=config['batch_size'], shuffle=False, num_workers=8)
    test_loader = DataLoader(ScalarDataset(features_norm, label_norm, test_idx),
                             batch_size=config['batch_size'], shuffle=False, num_workers=8)

    set_seed(config['seed'] + fold)
    model = build_model(config['model_type'], input_dim=13, dropout=config['dropout']).to(device)

    criterion = nn.HuberLoss(delta=1.0)
    optimizer = torch.optim.Adam(model.parameters(), lr=config['lr'],
                                 weight_decay=config['weight_decay'])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config['epochs'])

    best_val_loss = float('inf')
    patience_counter = 0
    best_model_path = f'../weights/best_model_fold{fold}.pth'

    for epoch in range(1, config['epochs'] + 1):
        train_loss = train_one_epoch(model, train_loader, optimizer, criterion, device)
        val_loss, _, _ = evaluate(model, val_loader, criterion, device)
        scheduler.step()

        if epoch % 20 == 0 or epoch == 1:
            print(f"  Epoch {epoch:3d} | 训练 MAE: {train_loss:.4f} | 验证 MAE: {val_loss:.4f}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            torch.save(model.state_dict(), best_model_path)
        else:
            patience_counter += 1
            if patience_counter >= config['patience']:
                print(f"  早停于 Epoch {epoch}")
                break

    model.load_state_dict(torch.load(best_model_path, map_location=device))
    _, preds_scaled, targets_scaled = evaluate(model, test_loader, criterion, device)

    preds = scaler_y.inverse_transform(preds_scaled.reshape(-1, 1)).flatten()
    targets = scaler_y.inverse_transform(targets_scaled.reshape(-1, 1)).flatten()

    mae = mean_absolute_error(targets, preds)
    rmse = np.sqrt(mean_squared_error(targets, preds))
    r2 = r2_score(targets, preds)

    print(f"\n  Fold {fold + 1} 测试集结果：")
    print(f"    MAE  : {mae:.4f} m")
    print(f"    RMSE : {rmse:.4f} m")
    print(f"    R²   : {r2:.4f}")

    return {
        'fold': fold + 1,
        'mae': mae,
        'rmse': rmse,
        'r2': r2,
        'scaler_X': scaler_X,
        'scaler_y': scaler_y,
        'model': model,
    }


# ============================================================
# 泛化验证（5折集成）
# ============================================================
def ensemble_evaluate_on_date(npz_path, target_date, fold_results, device, tag=''):
    print("\n" + "=" * 60)
    print(f"在 {target_date} 上验证（5折模型集成）")
    print("=" * 60)

    data = np.load(npz_path, allow_pickle=True)
    labels_all = data['label']
    scalars_all = data['scalar']
    times_all = data['time']

    time_dates = np.array([str(t)[:10] for t in times_all])
    target_date_norm = target_date

    mask = time_dates == target_date_norm
    if not np.any(mask):
        print(f"警告：未找到日期 {target_date_norm}")
        return None

    labels = labels_all[mask]
    scalars = scalars_all[mask]
    features = scalars[:, 2:]   # 保持13维

    print(f"测试样本数: {len(labels)}")
    print(f"标签均值: {labels.mean():.3f} m, 标准差: {labels.std():.3f} m")

    all_preds = []
    for r in fold_results:
        scaler_X = r['scaler_X']
        scaler_y = r['scaler_y']
        model = r['model']

        features_norm = scaler_X.transform(features).astype(np.float32)
        ds = ScalarDataset(features_norm, np.zeros(len(features), dtype=np.float32))
        loader = DataLoader(ds, batch_size=CONFIG['batch_size'],
                            shuffle=False, num_workers=8)

        model.eval()
        preds_scaled = []
        with torch.no_grad():
            for feat, _ in loader:
                feat = feat.to(device)
                preds_scaled.append(model(feat).cpu().numpy())

        preds_scaled = np.concatenate(preds_scaled)
        preds = scaler_y.inverse_transform(preds_scaled.reshape(-1, 1)).flatten()
        all_preds.append(preds)

    preds_ensemble = np.mean(all_preds, axis=0)

    mae = mean_absolute_error(labels, preds_ensemble)
    rmse = np.sqrt(mean_squared_error(labels, preds_ensemble))
    r2 = r2_score(labels, preds_ensemble)
    errors = preds_ensemble - labels

    print(f"\n结果（{tag}，5折集成）:")
    print(f"  MAE  : {mae:.4f} m")
    print(f"  RMSE : {rmse:.4f} m")
    print(f"  R²   : {r2:.4f}")
    print(f"  误差均值: {errors.mean():.3f} m, 误差标准差: {errors.std():.3f} m")

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    axes[0].scatter(labels, preds_ensemble, s=1, alpha=0.3, c='steelblue')
    lims = [min(labels.min(), preds_ensemble.min()), max(labels.max(), preds_ensemble.max())]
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
    plt.savefig(f'kfold_ensemble_{tag}_{target_date_norm.replace("/", "")}.png',
                dpi=300, bbox_inches='tight')
    plt.show()

    return {'mae': mae, 'rmse': rmse, 'r2': r2, 'n': len(labels)}


# ============================================================
# 主流程：5 折交叉验证
# ============================================================
def main():
    device = CONFIG['device']

    # ---- 加载训练数据（13维）----
    data = np.load(CONFIG['npz_path'], allow_pickle=True)
    labels = data['label']
    scalars = data['scalar']
    scalars_13 = scalars[:, 2:]   # 保持13维输入，剔除 sp_lon, sp_lat

    print(f"总样本数: {len(labels)}")
    print(f"特征维度: {scalars_13.shape[1]}")
    print(f"使用模型: {CONFIG['model_type']}")

    # ---- 5 折划分 ----
    kf = KFold(n_splits=CONFIG['n_folds'], shuffle=True, random_state=CONFIG['seed'])

    fold_results = []

    for fold, (train_val_idx, test_idx) in enumerate(kf.split(scalars_13)):
        # 从训练部分再划验证集
        n_val = int(len(train_val_idx) * CONFIG['val_ratio'])
        rng = np.random.RandomState(CONFIG['seed'] + fold)
        rng.shuffle(train_val_idx)
        val_idx = train_val_idx[:n_val]
        train_idx = train_val_idx[n_val:]

        result = train_single_fold(
            fold, train_idx, val_idx, test_idx,
            scalars_13, labels, CONFIG, device
        )
        fold_results.append(result)

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # ============================================================
    # 汇总
    # ============================================================
    print(f"\n\n{'#' * 60}")
    print(f"# {CONFIG['n_folds']} 折交叉验证汇总（{CONFIG['model_type']}，13维特征）")
    print(f"{'#' * 60}")

    mae_list = [r['mae'] for r in fold_results]
    rmse_list = [r['rmse'] for r in fold_results]
    r2_list = [r['r2'] for r in fold_results]

    print(f"\n{'Fold':<8} {'MAE (m)':<12} {'RMSE (m)':<12} {'R²':<10}")
    print(f"{'-' * 45}")
    for r in fold_results:
        print(f"{r['fold']:<8} {r['mae']:<12.4f} {r['rmse']:<12.4f} {r['r2']:<10.4f}")
    print(f"{'-' * 45}")
    print(f"{'平均':<8} {np.mean(mae_list):<12.4f} {np.mean(rmse_list):<12.4f} {np.mean(r2_list):<10.4f}")
    print(f"{'标准差':<8} {np.std(mae_list):<12.4f} {np.std(rmse_list):<12.4f} {np.std(r2_list):<10.4f}")
    print(f"{'#' * 60}")

    # 可视化
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    folds = [r['fold'] for r in fold_results]

    axes[0].bar(folds, mae_list, color='steelblue', edgecolor='black')
    axes[0].axhline(np.mean(mae_list), color='red', linestyle='--',
                    label=f'平均 MAE = {np.mean(mae_list):.4f} m')
    axes[0].set_xlabel('Fold'); axes[0].set_ylabel('MAE (m)')
    axes[0].set_title('各折 MAE 对比'); axes[0].legend(); axes[0].grid(alpha=0.3, axis='y')

    axes[1].bar(folds, rmse_list, color='salmon', edgecolor='black')
    axes[1].axhline(np.mean(rmse_list), color='red', linestyle='--',
                    label=f'平均 RMSE = {np.mean(rmse_list):.4f} m')
    axes[1].set_xlabel('Fold'); axes[1].set_ylabel('RMSE (m)')
    axes[1].set_title('各折 RMSE 对比'); axes[1].legend(); axes[1].grid(alpha=0.3, axis='y')

    axes[2].bar(folds, r2_list, color='mediumseagreen', edgecolor='black')
    axes[2].axhline(np.mean(r2_list), color='red', linestyle='--',
                    label=f'平均 R² = {np.mean(r2_list):.4f}')
    axes[2].set_xlabel('Fold'); axes[2].set_ylabel('R²')
    axes[2].set_title('各折 R² 对比'); axes[2].legend(); axes[2].grid(alpha=0.3, axis='y')

    plt.tight_layout()
    plt.savefig(f'kfold_results_{CONFIG["model_type"]}.png', dpi=300, bbox_inches='tight')
    plt.show()

    # ============================================================
    # 泛化验证（5折集成）
    # ============================================================
    result_gen = ensemble_evaluate_on_date(
        CONFIG['test_npz_path'],
        CONFIG['test_date'],
        fold_results,
        device,
        tag='20250930_泛化测试'
    )

    # ============================================================
    # 最终汇总
    # ============================================================
    print("\n" + "#" * 80)
    print("# 5 折交叉验证 + 泛化测试 最终汇总")
    print("#" * 80)
    print(f"{'实验':<40} {'样本数':<10} {'MAE (m)':<12} {'RMSE (m)':<12} {'R²':<10}")
    print("-" * 90)
    print(f"{'5折交叉验证（平均±标准差）':<40} {'-':<10} "
          f"{np.mean(mae_list):.4f}±{np.std(mae_list):.4f}  "
          f"{np.mean(rmse_list):.4f}±{np.std(rmse_list):.4f}  "
          f"{np.mean(r2_list):.4f}±{np.std(r2_list):.4f}")
    if result_gen:
        print(f"{'2025-09-30（5折集成泛化）':<40} {result_gen['n']:<10} "
              f"{result_gen['mae']:<12.4f} {result_gen['rmse']:<12.4f} {result_gen['r2']:<10.4f}")
    print("#" * 80)


if __name__ == '__main__':
    main()