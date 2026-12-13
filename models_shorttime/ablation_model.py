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
}

def set_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

set_seed(CONFIG['seed'])


# ============================================================
# 模型定义
# ============================================================
class BaselineMLP(nn.Module):
    """基线 MLP：无 SE、无残差"""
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


class SEBlock(nn.Module):
    """通道注意力模块"""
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


class SE_MLP(nn.Module):
    """仅 SE、无残差"""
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


class ResBlock(nn.Module):
    """仅残差、无 SE"""
    def __init__(self, in_dim, out_dim, dropout=0.2):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(in_dim, out_dim),
            nn.BatchNorm1d(out_dim), nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(out_dim, out_dim),
            nn.BatchNorm1d(out_dim)
        )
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
        return self.relu(out + residual)


class ResMLP(nn.Module):
    """仅残差、无 SE"""
    def __init__(self, input_dim=13, dropout=0.2):
        super().__init__()
        self.block1 = ResBlock(input_dim, 128, dropout)
        self.block2 = ResBlock(128, 128, dropout)
        self.block3 = ResBlock(128, 128, dropout)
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


class SEResBlock(nn.Module):
    """残差 + SE"""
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


class SEResMLP(nn.Module):
    """残差 + SE（完整模型）"""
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


def build_model(model_name, input_dim=13, dropout=0.2):
    if model_name == 'Baseline':
        return BaselineMLP(input_dim, dropout)
    elif model_name == 'SE_MLP':
        return SE_MLP(input_dim, dropout)
    elif model_name == 'ResMLP':
        return ResMLP(input_dim, dropout)
    elif model_name == 'SEResMLP':
        return SEResMLP(input_dim, dropout, reduction=4)
    else:
        raise ValueError(f"未知模型: {model_name}")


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


def train_and_test_model(model_name, features_norm, label_norm, labels,
                         train_idx, val_idx, test_idx, scaler_y, config, device):
    """训练单个模型并返回测试集指标"""
    print(f"\n{'=' * 70}")
    print(f"开始训练模型: {model_name}")
    print(f"{'=' * 70}")

    # ---- DataLoader ----
    train_loader = DataLoader(ScalarDataset(features_norm, label_norm, train_idx),
                              batch_size=config['batch_size'], shuffle=True,
                              num_workers=16, drop_last=True)
    val_loader = DataLoader(ScalarDataset(features_norm, label_norm, val_idx),
                            batch_size=config['batch_size'], shuffle=False, num_workers=16)
    test_loader = DataLoader(ScalarDataset(features_norm, label_norm, test_idx),
                             batch_size=config['batch_size'], shuffle=False, num_workers=16)

    # ---- 模型 ----
    set_seed(config['seed'])
    model = build_model(model_name, input_dim=13, dropout=config['dropout']).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"参数量: {n_params:,}")

    criterion = nn.HuberLoss(delta=1.0)
    optimizer = torch.optim.Adam(model.parameters(), lr=config['lr'],
                                 weight_decay=config['weight_decay'])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config['epochs'])

    # ---- 训练 ----
    best_val_loss = float('inf')
    patience_counter = 0
    best_model_path = f'../weights/best_model_{model_name}.pth'

    # for epoch in range(1, config['epochs'] + 1):
    #     train_loss = train_one_epoch(model, train_loader, optimizer, criterion, device)
    #     val_loss, _, _ = evaluate(model, val_loader, criterion, device)
    #     scheduler.step()
    #
    #     if epoch % 20 == 0 or epoch == 1:
    #         print(f"  Epoch {epoch:3d} | 训练 MAE: {train_loss:.4f} | 验证 MAE: {val_loss:.4f}")
    #
    #     if val_loss < best_val_loss:
    #         best_val_loss = val_loss
    #         patience_counter = 0
    #         torch.save(model.state_dict(), best_model_path)
    #     else:
    #         patience_counter += 1
    #         if patience_counter >= config['patience']:
    #             print(f"  早停于 Epoch {epoch}")
    #             break

    # ---- 测试 ----
    model.load_state_dict(torch.load(best_model_path, map_location=device))
    _, preds_scaled, targets_scaled = evaluate(model, test_loader, criterion, device)

    preds = scaler_y.inverse_transform(preds_scaled.reshape(-1, 1)).flatten()
    targets = scaler_y.inverse_transform(targets_scaled.reshape(-1, 1)).flatten()

    mae = mean_absolute_error(targets, preds)
    rmse = np.sqrt(mean_squared_error(targets, preds))
    r2 = r2_score(targets, preds)

    print(f"\n  {model_name} 测试集结果：")
    print(f"    MAE  : {mae:.4f} m")
    print(f"    RMSE : {rmse:.4f} m")
    print(f"    R²   : {r2:.4f}")

    return {
        'model': model_name,
        'n_params': n_params,
        'mae': mae,
        'rmse': rmse,
        'r2': r2,
        'model_obj': model,
    }


# ============================================================
# 主流程：四模型消融实验
# ============================================================
def main():
    device = CONFIG['device']

    # ---- 加载训练数据（13维）----
    data = np.load(CONFIG['npz_path'], allow_pickle=True)
    labels = data['label']
    scalars = data['scalar']
    scalars_13 = scalars[:, 2:]   # 剔除 sp_lon, sp_lat

    print(f"总样本数: {len(labels)}")
    print(f"特征维度: {scalars_13.shape[1]}")

    # ---- 固定随机划分（所有模型共用）----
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

    # ---- 固定标准化（所有模型共用）----
    scaler_X = StandardScaler()
    scaler_y = StandardScaler()
    scaler_X.fit(scalars_13[train_idx])
    scaler_y.fit(labels[train_idx].reshape(-1, 1))

    features_norm = scaler_X.transform(scalars_13).astype(np.float32)
    label_norm = scaler_y.transform(labels.reshape(-1, 1)).flatten().astype(np.float32)

    # ---- 依次训练 4 个模型 ----
    model_names = ['Baseline', 'SE_MLP', 'ResMLP', 'SEResMLP']
    results = []

    for model_name in model_names:
        result = train_and_test_model(
            model_name, features_norm, label_norm, labels,
            train_idx, val_idx, test_idx, scaler_y, CONFIG, device
        )
        results.append(result)

        # 释放显存
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # ============================================================
    # 汇总消融实验表
    # ============================================================
    print(f"\n\n{'#' * 80}")
    print(f"# 模块消融实验结果汇总（13维特征，短周期数据）")
    print(f"{'#' * 80}")
    print(f"{'模型':<12} {'SE':<6} {'残差':<6} {'参数量':<12} {'MAE (m)':<12} {'RMSE (m)':<12} {'R²':<10}")
    print(f"{'-' * 80}")

    ablation_config = {
        'Baseline': ('✗', '✗'),
        'SE_MLP': ('✓', '✗'),
        'ResMLP': ('✗', '✓'),
        'SEResMLP': ('✓', '✓'),
    }

    for r in results:
        se_flag, res_flag = ablation_config[r['model']]
        print(f"{r['model']:<12} {se_flag:<6} {res_flag:<6} {r['n_params']:<12,} "
              f"{r['mae']:<12.4f} {r['rmse']:<12.4f} {r['r2']:<10.4f}")
    print(f"{'#' * 80}")

    # ---- 计算相对基线提升 ----
    baseline_rmse = results[0]['rmse']
    print(f"\n相对 Baseline 的 RMSE 提升：")
    for r in results[1:]:
        improvement = (baseline_rmse - r['rmse']) / baseline_rmse * 100
        print(f"  {r['model']}: {improvement:+.1f}%")

    # ============================================================
    # 可视化对比
    # ============================================================
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    models = [r['model'] for r in results]
    colors = ['#A0A0A0', '#5B9BD5', '#ED7D31', '#70AD47']  # 灰、蓝、橙、绿

    # MAE
    bars = axes[0].bar(models, [r['mae'] for r in results], color=colors, edgecolor='black')
    axes[0].set_ylabel('MAE (m)')
    axes[0].set_title('各模型 MAE 对比')
    axes[0].grid(alpha=0.3, axis='y')
    for bar, r in zip(bars, results):
        axes[0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
                     f"{r['mae']:.3f}", ha='center', va='bottom', fontsize=9)

    # RMSE
    bars = axes[1].bar(models, [r['rmse'] for r in results], color=colors, edgecolor='black')
    axes[1].set_ylabel('RMSE (m)')
    axes[1].set_title('各模型 RMSE 对比')
    axes[1].grid(alpha=0.3, axis='y')
    for bar, r in zip(bars, results):
        axes[1].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.03,
                     f"{r['rmse']:.3f}", ha='center', va='bottom', fontsize=9)

    # R²
    bars = axes[2].bar(models, [r['r2'] for r in results], color=colors, edgecolor='black')
    axes[2].set_ylabel('R²')
    axes[2].set_ylim(0.99, 1.0)
    axes[2].set_title('各模型 R² 对比')
    axes[2].grid(alpha=0.3, axis='y')
    for bar, r in zip(bars, results):
        axes[2].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.0001,
                     f"{r['r2']:.4f}", ha='center', va='bottom', fontsize=9)

    plt.tight_layout()
    # plt.savefig('ablation_study_results.png', dpi=300, bbox_inches='tight')
    plt.show()
    print(f"\n消融实验对比图已保存: ablation_study_results.png")

    # ============================================================
    # 保存汇总表
    # ============================================================
    summary_df = pd.DataFrame([
        {
            'Model': r['model'],
            'SE': ablation_config[r['model']][0],
            'Residual': ablation_config[r['model']][1],
            'Params': r['n_params'],
            'MAE_m': round(r['mae'], 4),
            'RMSE_m': round(r['rmse'], 4),
            'R2': round(r['r2'], 4),
        }
        for r in results
    ])
    summary_df.to_csv('ablation_study_summary.csv', index=False)
    print(f"消融实验汇总表已保存: ablation_study_summary.csv")

    print(f"\n{'=' * 70}")
    print("模块消融实验完成")
    print(f"{'=' * 70}")


if __name__ == '__main__':
    main()