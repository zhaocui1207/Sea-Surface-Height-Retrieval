# CYGNSS 海面高反演：数据多样性与模型复杂度的对照研究

本仓库包含论文对应的代码与实验配置：

**数据多样性优先于模型复杂度：CYGNSS 海面高反演的泛化瓶颈与 SEResMLP 验证**
（Data Diversity Takes Precedence Over Model Complexity: Generalization Bottleneck in CYGNSS Sea Surface Height Retrieval and Validation with SEResMLP）

本项目围绕一个核心问题展开：在基于深度学习的 CYGNSS 海面高（Sea Surface Height, SSH）反演中，模型的泛化瓶颈究竟主要来自模型容量，还是来自训练数据的时间覆盖范围？本文通过控制变量实验，在短期与长期训练数据集下对比基线模型 BaselineMLP 与本文提出的 SEResMLP（融合 SE 通道注意力与残差连接的 MLP），并在距训练集约 9 个月的独立测试集上检验跨时间泛化能力。

## 主要结论与亮点

- 构建三套数据集：
  - 短期数据集：2024-12-18 至 2024-12-31 连续 14 天，636,141 条有效样本；
  - 长期数据集：2023-08 至 2024-12 约 16 个月内随机抽取 30 天，1,484,243 条有效样本；
  - 独立跨时间测试集：2025-09-30 全天，76,144 条有效样本。
- 对比两种不同复杂度的模型：
  - BaselineMLP：27,265 个参数；
  - SEResMLP：121,441 个参数，融合 SE 通道注意力与残差连接。
- 主要发现：
  - 在相同短期训练数据下，模型由 BaselineMLP 升级为 SEResMLP 后，同分布 RMSE 由 2.7431 m 降至 1.0106 m；
  - 在提前 9 个月的泛化测试中，同样的模型升级仅使 RMSE 由 17.1471 m 降至 15.3520 m（改善约 1.8 m）；
  - 对同一 SEResMLP，仅将训练数据由 2 周扩展为约 16 个月内随机 30 天，泛化 RMSE 即由 15.3520 m 降至 5.8657 m（改善约 9.49 m）；
  - 训练数据时间跨度对泛化误差的约束强度约为模型架构升级的数倍；
  - 5 折交叉验证表明 SEResMLP 具有良好稳定性（RMSE 均值 1.0186 m，标准差 0.0252 m）。

## 仓库结构

```text
Sea-Surface-Height-Retrieval/
├── preprocess/                  # CYGNSS L1 级数据预处理脚本
│   ├── process1_cygnss.py       # 从 .nc 文件提取 15 维特征
│   ├── process2_cygnss.py       # 匹配 SSH 标签并生成 .npz 数据集
│   └── ...
├── models_shorttime/            # 短期数据集对应的模型与训练脚本
│   ├── ScalarOnlyMlp_model.py   # 基线模型 BaselineMLP
│   ├── MLP_ATT_model.py         # SEResMLP
│   ├── ablation_model.py        # 消融实验
│   └── 5fold_MLP_ATT_model.py   # 5 折交叉验证
├── models_longtime/             # 长期数据集对应的模型与训练脚本
│   ├── ScalarOnlyMlp_model.py
│   ├── MLP_ATT_model.py
│   └── scaler_*.pkl             # 训练集拟合的标准化参数
├── requirements.txt
└── README.md
```

> 说明：大体积数据文件（`*.nc`、`*.npz`、`*.csv`、`*.pth`）以及 `preprocess/DTU18/`、`preprocess/DTU23/` 目录已通过 `.gitignore` 排除，不纳入版本控制，需另行获取。

## 数据说明

输入数据采用 CYGNSS L1 级 DDM 产品（V2.1 版本），可从 NASA PO.DAAC 免费下载：

- https://podaac.jpl.nasa.gov/dataset/CYGNSS_L1_V2.1

SSH 标签由以下模型联合构建：

- DTU18 平均海面模型；
- DTU23 全球海洋潮汐模型（丹麦技术大学）。

每条观测样本表示为 15 维特征向量，涵盖延迟特征、多普勒特征、质量特征、几何特征和速度特征。具体定义请参考论文正文及 `preprocess/` 下的预处理脚本。

## 运行环境

- Python 3.11+
- PyTorch 2.x
- NumPy、Pandas、SciPy、scikit-learn
- xarray、netCDF4
- Matplotlib、Cartopy
- tqdm

安装依赖：

```bash
pip install -r requirements.txt
```

如需使用 GPU 训练，请按 PyTorch 官方说明安装对应 CUDA 版本，例如：

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu121
```

## 使用方法

### 1. 预处理 CYGNSS 数据

修改 `preprocess/process1_cygnss.py` 和 `preprocess/process2_cygnss.py` 中的本地 CYGNSS `.nc` 文件路径，然后运行：

```bash
python preprocess/process1_cygnss.py
python preprocess/process2_cygnss.py
```

脚本会生成特征表和压缩后的 `.npz` 数据集，供模型训练使用。

### 2. 训练与评估模型

短期数据集实验：

```bash
python models_shorttime/ScalarOnlyMlp_model.py
python models_shorttime/MLP_ATT_model.py
```

长期数据集实验：

```bash
python models_longtime/ScalarOnlyMlp_model.py
python models_longtime/MLP_ATT_model.py
```

消融实验与交叉验证：

```bash
python models_shorttime/ablation_model.py
python models_shorttime/5fold_MLP_ATT_model.py
```

各脚本中的路径、超参数与输出位置请按实际环境调整。

## 主要结果

论文中报告的部分结果如下：

| 模型        | 训练数据集 | MAE (m) | RMSE (m) | R²     |
| ----------- | ---------- | ------- | -------- | ------ |
| BaselineMLP | 短期数据集 | 1.9559  | 2.7431   | 0.9929 |
| SEResMLP    | 短期数据集 | 0.6983  | 1.0106   | 0.9990 |
| BaselineMLP | 长期数据集 | 3.1243  | 4.3797   | 0.9802 |
| SEResMLP    | 长期数据集 | 1.3034  | 1.8820   | 0.9963 |

独立测试集（2025-09-30）上的跨时间泛化结果：

| 模型        | 训练数据集 | MAE (m) | RMSE (m) | R²     |
| ----------- | ---------- | ------- | -------- | ------ |
| BaselineMLP | 短期数据集 | 12.5399 | 17.1471  | 0.6646 |
| SEResMLP    | 短期数据集 | 10.2622 | 15.3520  | 0.7311 |
| BaselineMLP | 长期数据集 | 5.4243  | 8.0700   | 0.9257 |
| SEResMLP    | 长期数据集 | 2.6561  | 5.8657   | 0.9607 |

## 引用方式

如果您在研究中使用了本仓库的代码或数据，请引用：

```bibtex
@article{
}
```

## 许可说明

本项目面向学术与研究用途开放。如需商业使用，请先联系作者。
