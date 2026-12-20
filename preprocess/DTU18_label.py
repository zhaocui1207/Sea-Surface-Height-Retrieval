"""
提取平均海面高模型MSSH
"""
import pandas as pd
import numpy as np
from scipy.spatial import cKDTree

def load_dtu(file_path):
    data = pd.read_csv(file_path, sep="\s+", header=None, names=["longitude", "latitude", "sea_level","error"])
    return data

def interpolate_sea_level(zuobiao_data, dtu_data, lon_col='sp_lon', lat_col='sp_lat'):
    # 基于DTU数据对给定经纬度插值海面高
    dtu_coords = dtu_data[["longitude", "latitude"]].values
    dtu_tree = cKDTree(dtu_coords)

    sea_levels = []

    for index, row in zuobiao_data.iterrows():
        point = [row[lon_col], row[lat_col]]  # 使用索引访问没有列名的DataFrame
        distance, idx = dtu_tree.query(point, k=4)  # 查询最近的4个点

        nearest_sea_levels = dtu_data.iloc[idx]["sea_level"].values
        nearest_distances = distance

        weights = 1 / nearest_distances
        normalized_weights = weights / np.sum(weights)
        interpolated_sea_level = np.sum(normalized_weights * nearest_sea_levels)

        sea_levels.append(interpolated_sea_level)

    return sea_levels


def get_zuobiao_data_with_dtu(dtu_file, data_csv_path, lon_min, lon_max,
                              lon_col='sp_lon'):
    """
    基于DTU模型提取指定经度范围内的数据，并计算海面高插值。

    返回:
        pandas.DataFrame: 筛选后的数据，包含原始所有列及新增的 'sea_level' 列
    """
    # 1. 加载DTU模型
    dtu_data = load_dtu(dtu_file)

    # 2. 读取原始数据（所有列）
    df = pd.read_csv(data_csv_path)
    df_sub = df.copy()

    # 3. 确保经纬度列为数值类型
    df_sub[lon_col] = pd.to_numeric(df_sub[lon_col], errors='coerce')

    # 4. 按经度范围筛选
    mask = (df_sub[lon_col] >= lon_min) & (df_sub[lon_col] < lon_max)
    zuobiao_data = df_sub.loc[mask].copy()

    interpolated_sea_levels = interpolate_sea_level(zuobiao_data, dtu_data)
    # 6. 添加新列
    zuobiao_data['sea_level'] = interpolated_sea_levels

    return zuobiao_data

def main():
    data_csv_path = "../datas_cygnss/features_20250930_20250930.csv"
    save_path = '../datas_cygnss/data_withMSSH_20250930_20250930.csv'

    zuobiao_0_30 = get_zuobiao_data_with_dtu(
        dtu_file="./DTU18/dtu18_mss_0_30.pt",
        data_csv_path=data_csv_path,
        lon_min=0,
        lon_max=30
    )
    print("合并完成，zuobiao_0_30 行数:", len(zuobiao_0_30))
    zuobiao_30_60 = get_zuobiao_data_with_dtu(
        dtu_file="./DTU18/dtu18_mss_30_60.pt",
        data_csv_path=data_csv_path,
        lon_min=30,
        lon_max=60
    )
    print("合并完成，zuobiao_30_60 行数:", len(zuobiao_30_60))
    zuobiao_60_90 = get_zuobiao_data_with_dtu(
        dtu_file="./DTU18/dtu18_mss_60_90.pt",
        data_csv_path=data_csv_path,
        lon_min=60,
        lon_max=90
    )
    print("合并完成，zuobiao_60_90 行数:", len(zuobiao_60_90))
    zuobiao_90_120 = get_zuobiao_data_with_dtu(
        dtu_file="./DTU18/dtu18_mss_90_120.pt",
        data_csv_path=data_csv_path,
        lon_min=90,
        lon_max=120
    )
    print("合并完成，zuobiao_90_120 行数:", len(zuobiao_90_120))
    zuobiao_120_150 = get_zuobiao_data_with_dtu(
        dtu_file="./DTU18/dtu18_mss_120_150.pt",
        data_csv_path=data_csv_path,
        lon_min=120,
        lon_max=150
    )
    print("合并完成，zuobiao_120_150 行数:", len(zuobiao_120_150))
    zuobiao_150_180 = get_zuobiao_data_with_dtu(
        dtu_file="./DTU18/dtu18_mss_150_180.pt",
        data_csv_path=data_csv_path,
        lon_min=150,
        lon_max=180
    )
    print("合并完成，zuobiao_150_180 行数:", len(zuobiao_150_180))
    zuobiao_180_210 = get_zuobiao_data_with_dtu(
        dtu_file="./DTU18/dtu18_mss_180_210.pt",
        data_csv_path=data_csv_path,
        lon_min=180,
        lon_max=210
    )
    print("合并完成，zuobiao_180_210 行数:", len(zuobiao_180_210))
    zuobiao_210_240 = get_zuobiao_data_with_dtu(
        dtu_file="./DTU18/dtu18_mss_210_240.pt",
        data_csv_path=data_csv_path,
        lon_min=210,
        lon_max=240
    )
    print("合并完成，zuobiao_210_240 行数:", len(zuobiao_210_240))
    zuobiao_240_270 = get_zuobiao_data_with_dtu(
        dtu_file="./DTU18/dtu18_mss_240_270.pt",
        data_csv_path=data_csv_path,
        lon_min=240,
        lon_max=270
    )
    print("合并完成，zuobiao_240_270 行数:", len(zuobiao_240_270))
    zuobiao_270_300 = get_zuobiao_data_with_dtu(
        dtu_file="./DTU18/dtu18_mss_270_300.pt",
        data_csv_path=data_csv_path,
        lon_min=270,
        lon_max=300
    )
    print("合并完成，zuobiao_270_300 行数:", len(zuobiao_270_300))
    zuobiao_300_330 = get_zuobiao_data_with_dtu(
        dtu_file="./DTU18/dtu18_mss_300_330.pt",
        data_csv_path=data_csv_path,
        lon_min=300,
        lon_max=330
    )
    print("合并完成，zuobiao_300_330 行数:", len(zuobiao_300_330))
    zuobiao_330_360 = get_zuobiao_data_with_dtu(
        dtu_file="./DTU18/dtu18_mss_330_360.pt",
        data_csv_path=data_csv_path,
        lon_min=330,
        lon_max=360
    )
    print("合并完成，zuobiao_330_360 行数:", len(zuobiao_330_360))


    zuobiao_all = pd.concat([zuobiao_0_30, zuobiao_30_60, zuobiao_60_90, zuobiao_90_120, zuobiao_120_150,
                             zuobiao_150_180, zuobiao_180_210, zuobiao_210_240, zuobiao_240_270,
                             zuobiao_270_300, zuobiao_300_330, zuobiao_330_360], ignore_index=True)
    zuobiao_all.to_csv(save_path, index=False)
    print("合并完成，行数:", len(zuobiao_all))


if __name__ == "__main__":
    main()