import numpy as np
import xarray as xr
import os
import time
from tqdm import tqdm
import pandas as pd
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature


# ============================================================
# DDM 预处理函数：对数变换 + 噪声扣除 + 归一化
# ============================================================
def preprocess_ddm(ddm_raw):
    """稳健的 DDM 预处理（同上）"""
    ddm_raw = np.asarray(ddm_raw, dtype=np.float64)
    ddm_raw = np.nan_to_num(ddm_raw, nan=0.0, posinf=0.0, neginf=0.0)
    ddm_raw = np.abs(ddm_raw)

    noise = np.percentile(ddm_raw, 5)
    ddm_clean = ddm_raw - noise
    ddm_clean = np.maximum(ddm_clean, 0)

    ddm_max = ddm_clean.max()
    if ddm_max <= 0:
        return np.zeros_like(ddm_clean, dtype=np.float32)
    ddm_norm = ddm_clean / ddm_max

    ddm_log = np.log10(ddm_norm + 0.01)
    ddm_min = ddm_log.min()
    ddm_max = ddm_log.max()
    if ddm_max - ddm_min > 1e-8:
        ddm_log = (ddm_log - ddm_min) / (ddm_max - ddm_min)
    return ddm_log.astype(np.float32)



# ============================================================
# 标签匹配函数
# ============================================================
def build_label_lookup(label_csv_path):
    """
    读取标签文件，构建 (Time, lon_2, lat_2) -> ssh_tide 的查找字典。
    Time 统一为 'YYYY-MM-DD HH:MM:SS' 格式；
    经纬度四舍五入到小数点后两位。
    """
    print(f"正在加载标签文件: {label_csv_path}")
    df = pd.read_csv(label_csv_path)

    required = ['Time', 'sp_lon', 'sp_lat', 'ssh_tide']
    for c in required:
        if c not in df.columns:
            raise ValueError(f"标签文件缺少列: {c}")

    # 统一时间格式为 'YYYY-MM-DD HH:MM:SS'
    df['Time'] = pd.to_datetime(df['Time']).dt.strftime('%Y/%m/%d %H:%M:%S')

    # 经纬度四舍五入到两位小数
    df['lon_2'] = df['sp_lon'].round(0)
    df['lat_2'] = df['sp_lat'].round(0)

    lookup = {}
    for _, row in df.iterrows():
        key = (row['Time'], row['lon_2'], row['lat_2'])
        lookup[key] = row['ssh_tide']

    print(f"标签查找表构建完成，共 {len(lookup)} 条记录")
    return lookup


if __name__ == "__main__":
    start_time = time.time()

    # ============================================================
    # 路径与日期配置
    # ============================================================
    base_folder = 'D:\\cygnss'
    dates = [
        # '2023-08-20','2023-08-21','2023-08-22', '2023-08-23',
        #      '2023-09-01', '2023-09-02', '2023-09-03','2023-09-28', '2023-09-29', '2023-09-30',
        #      '2024-06-01', '2024-06-02', '2024-06-03','2024-08-01', '2024-08-02','2024-08-03'
        #      '2024-09-25', '2024-09-26','2024-09-27','2024-09-28','2024-09-29', '2024-09-30',
        # '2024-12-18', '2024-12-19', '2024-12-20', '2024-12-21', '2024-12-23', '2024-12-23', '2024-12-24',
        # '2024-12-25', '2024-12-26', '2024-12-27', '2024-12-28', '2024-12-29', '2024-12-30', '2024-12-31',
        #       '2024-12-30', '2024-12-31',
        '2025-09-30'
    ]
    # 标签文件路径
    label_csv_path = '../datas_cygnss/data_withMSSHTide_20250930_20250930.csv'

    # 输出文件名
    date_tag = f"{dates[0].replace('-', '')}_{dates[-1].replace('-', '')}"
    output_folder = './'
    result_file = f'../datas_cygnss/features_{date_tag}.csv'
    npz_file = f'../datas_cygnss/cygnss_dataset_{date_tag}.npz'
    title_name = f'CYGNSS Specular Point Track ({dates[0]} ~ {dates[-1]})'
    image_name = f'./images/track_with_map_{date_tag}.png'

    os.makedirs(os.path.dirname(result_file), exist_ok=True)
    os.makedirs(os.path.dirname(image_name), exist_ok=True)

    # ============================================================
    # 构建标签查找表
    # ============================================================
    label_lookup = build_label_lookup(label_csv_path)

    ddm_channels = range(4)
    snr_threshold = 5.0
    inc_angle_max = 60.0
    rx_gain_min = 5.0

    # ---- 全局收集列表 ----
    all_ddm = []
    all_scalar = []
    all_times = []
    all_lon = []
    all_lat = []
    all_label = []       # 新增：收集标签

    # 统计匹配情况
    matched_count = 0
    unmatched_count = 0

    # ============================================================
    # 逐天遍历文件夹
    # ============================================================
    for date in dates:
        nc_folder_path = os.path.join(base_folder, date)

        if not os.path.exists(nc_folder_path):
            print(f"警告：文件夹不存在，跳过 → {nc_folder_path}")
            continue

        nc_files = [f for f in os.listdir(nc_folder_path) if f.endswith('.nc')]

        if not nc_files:
            print(f"警告：文件夹中没有 .nc 文件，跳过 → {nc_folder_path}")
            continue

        print(f"\n{'=' * 60}")
        print(f"正在处理日期：{date}，共 {len(nc_files)} 个文件")
        print(f"{'=' * 60}")

        for nc_file in tqdm(nc_files, desc=f"处理 {date}"):
            file_path = os.path.join(nc_folder_path, nc_file)
            try:
                with xr.open_dataset(file_path) as ds:
                    # ---- 加载所有变量 ----
                    quality_flags = ds['quality_flags'].values
                    power_analog = ds['power_analog'].values
                    nan_mask = np.isnan(power_analog).any(axis=(2, 3))  # (N, 4)

                    sp_delay = ds['brcs_ddm_sp_bin_delay_row'].values
                    peak_bin_delay_row = ds['brcs_ddm_peak_bin_delay_row'].values
                    dopp_col = ds['brcs_ddm_sp_bin_dopp_col'].values
                    peak_bin_dopp_col = ds['brcs_ddm_peak_bin_dopp_col'].values

                    ddm_snr = ds['ddm_snr'].values
                    sp_inc_angle = ds['sp_inc_angle'].values
                    sp_rx_gain = ds['sp_rx_gain'].values
                    tx_sp_range = ds['tx_to_sp_range'].values
                    rx_sp_range = ds['rx_to_sp_range'].values
                    Tx = ds['tx_vel_x'].values
                    Ty = ds['tx_vel_y'].values
                    Tz = ds['tx_vel_z'].values
                    Rx = ds['sc_vel_x'].values
                    Ry = ds['sc_vel_y'].values
                    Rz = ds['sc_vel_z'].values

                    sp_lon = ds['sp_lon'].values
                    sp_lat = ds['sp_lat'].values
                    ddm_time_raw = ds['ddm_timestamp_utc'].values
                    # 统一时间格式为 'YYYY-MM-DD HH:MM:SS'
                    time_str = pd.to_datetime(ddm_time_raw).strftime('%Y/%m/%d %H:%M:%S')

                    N = power_analog.shape[0]

                    for ddm in ddm_channels:
                        mask = np.ones(N, dtype=bool)
                        mask &= (quality_flags[:, ddm] == 0)
                        mask &= (ddm_snr[:, ddm] >= snr_threshold)
                        mask &= (sp_inc_angle[:, ddm] <= inc_angle_max)
                        mask &= (sp_rx_gain[:, ddm] >= rx_gain_min)
                        mask &= (sp_delay[:, ddm] >= 2) & (sp_delay[:, ddm] <= 14)
                        mask &= (dopp_col[:, ddm] >= 2) & (dopp_col[:, ddm] <= 8)
                        mask &= ~nan_mask[:, ddm]  # 剔除含 NaN 的样本

                        if not np.any(mask):
                            continue

                        time_str_f = time_str[mask]
                        ddm_slice_f = power_analog[:, ddm, :, :][mask]

                        # ---- 提取标量特征 ----
                        sp_delay_f = sp_delay[mask, ddm].reshape(-1, 1)
                        peak_bin_delay_row_f = peak_bin_delay_row[mask, ddm].reshape(-1, 1)
                        dopp_col_f = dopp_col[mask, ddm].reshape(-1, 1)
                        peak_bin_dopp_col_f = peak_bin_dopp_col[mask, ddm].reshape(-1, 1)

                        ddm_snr_f = ddm_snr[mask, ddm].reshape(-1, 1)
                        sp_inc_angle_f = sp_inc_angle[mask, ddm].reshape(-1, 1)
                        sp_rx_gain_f = sp_rx_gain[mask, ddm].reshape(-1, 1)
                        tx_sp_range_f = tx_sp_range[mask, ddm].reshape(-1, 1)
                        rx_sp_range_f = rx_sp_range[mask, ddm].reshape(-1, 1)
                        Tx_f = Tx[mask, ddm].reshape(-1, 1)
                        Ty_f = Ty[mask, ddm].reshape(-1, 1)
                        Tz_f = Tz[mask, ddm].reshape(-1, 1)
                        Rx_f = Rx[mask].reshape(-1, 1)
                        Ry_f = Ry[mask].reshape(-1, 1)
                        Rz_f = Rz[mask].reshape(-1, 1)
                        sp_lon_f = sp_lon[mask, ddm].reshape(-1, 1)
                        sp_lat_f = sp_lat[mask, ddm].reshape(-1, 1)

                        # ---- 拼接标量矩阵 ----
                        rows = np.hstack([
                            sp_lon_f, sp_lat_f,
                            sp_delay_f, peak_bin_delay_row_f,
                            ddm_snr_f,
                            sp_inc_angle_f, sp_rx_gain_f,
                            tx_sp_range_f, rx_sp_range_f,
                            Tx_f, Ty_f, Tz_f,
                            Rx_f, Ry_f, Rz_f
                        ])

                        # ---- 按时间去重，每秒保留一条 ----
                        temp_df = pd.DataFrame(rows)
                        temp_df.insert(0, 'Time', time_str_f)
                        temp_df['__ddm_idx__'] = np.arange(len(temp_df))
                        temp_df = temp_df.drop_duplicates(subset='Time', keep='first')

                        keep_idx = temp_df['__ddm_idx__'].values
                        time_unique = temp_df['Time'].values
                        rows_unique = temp_df.drop(['Time', '__ddm_idx__'], axis=1).values
                        ddm_unique = ddm_slice_f[keep_idx]


                        # ============================================================
                        # 新增：逐样本匹配标签
                        # ============================================================
                        match_idx = []           # 记录匹配成功的样本索引
                        labels_matched = []      # 对应的标签值


                        for j in range(len(rows_unique)):
                            lon_2 = round(float(rows_unique[j, 0]))
                            lat_2  = round(float(rows_unique[j, 1]))
                            key = (time_unique[j], lon_2, lat_2)

                            if key in label_lookup:
                                match_idx.append(j)
                                labels_matched.append(label_lookup[key])
                                matched_count += 1
                            else:
                                unmatched_count += 1

                        if not match_idx:
                            continue

                        # 用匹配成功的索引筛选 DDM 和标量
                        match_idx = np.array(match_idx)
                        ddm_matched = ddm_unique[match_idx]
                        rows_matched = rows_unique[match_idx]
                        time_matched = time_unique[match_idx]
                        labels_matched = np.array(labels_matched, dtype=np.float32)

                        # ---- 逐样本预处理 DDM ----
                        ddm_processed = np.stack(
                            [preprocess_ddm(ddm_matched[k]) for k in range(len(ddm_matched))],
                            axis=0
                        )

                        # ---- 收集到全局列表 ----
                        all_ddm.append(ddm_processed)
                        all_scalar.append(rows_matched)
                        all_times.append(time_matched)
                        all_lon.append(rows_matched[:, 0])
                        all_lat.append(rows_matched[:, 1])
                        all_label.append(labels_matched)

            except Exception as e:
                print(f"处理文件 {nc_file} 时出错: {e}")
                continue

    # ============================================================
    # 保存结果
    # ============================================================
    if all_ddm:
        final_ddm = np.vstack(all_ddm)
        final_scalar = np.vstack(all_scalar)
        final_times = np.concatenate(all_times)
        final_lon = np.concatenate(all_lon)
        final_lat = np.concatenate(all_lat)
        final_label = np.concatenate(all_label)

        print(f"\n{'=' * 60}")
        print(f"数据汇总（{dates[0]} ~ {dates[-1]}）")
        print(f"{'=' * 60}")
        print(f"总样本数: {len(final_ddm)}")
        print(f"DDM 形状:  {final_ddm.shape}")
        print(f"标量形状:  {final_scalar.shape}")
        print(f"标签形状:  {final_label.shape}")
        print(f"\n标签匹配统计：")
        print(f"  匹配成功: {matched_count}")
        print(f"  匹配失败: {unmatched_count}")
        total = matched_count + unmatched_count
        if total > 0:
            print(f"  匹配成功率: {matched_count / total * 100:.2f}%")

        # 按日期统计样本数
        time_dates = pd.to_datetime(final_times).date
        date_counts = pd.Series(time_dates).value_counts().sort_index()
        print(f"\n各日期样本数：")
        for d, c in date_counts.items():
            print(f"  {d}: {c}")

        # 标签统计
        print(f"\n标签统计：")
        print(f"  均值: {final_label.mean():.4f} m")
        print(f"  标准差: {final_label.std():.4f} m")
        print(f"  最小值: {final_label.min():.4f} m")
        print(f"  最大值: {final_label.max():.4f} m")

        # ---- 保存为 npz ----
        np.savez_compressed(
            npz_file,
            ddm=final_ddm,
            scalar=final_scalar,
            label=final_label,      # 新增标签
            time=final_times,
            lon=final_lon,
            lat=final_lat
        )
        print(f"\n数据已保存至: {npz_file}")

        # ---- 保存 CSV ----
        df = pd.DataFrame(final_scalar, columns=[
            'sp_lon', 'sp_lat',
            'sp_delay', 'peak_bin_delay_row',
            'ddm_snr',
            'sp_inc_angle', 'sp_rx_gain',
            'tx_sp_range', 'rx_sp_range',
            'Tx', 'Ty', 'Tz',
            'Rx', 'Ry', 'Rz'
        ])
        df.insert(0, 'Time', final_times)
        df.insert(len(df.columns), 'ssh_tide', final_label)
        # df.to_csv(result_file, index=False)
        # print(f"标量特征已保存至: {result_file}")

        # ---- 可视化轨迹 ----
        fig = plt.figure(figsize=(14, 9))
        ax = plt.axes(projection=ccrs.PlateCarree())
        ax.add_feature(cfeature.OCEAN, color='lightblue')
        ax.add_feature(cfeature.LAND, color='lightgray', zorder=1)
        ax.add_feature(cfeature.COASTLINE, linewidth=0.5)

        colors = ['blue', 'red', 'green']
        for i, date in enumerate(dates):
            mask = np.array([str(d) == date for d in time_dates])
            if np.any(mask):
                ax.scatter(final_lon[mask], final_lat[mask],
                           s=0.5, c=colors[i % len(colors)], alpha=0.5,
                           marker='.', transform=ccrs.PlateCarree(),
                           label=date, zorder=2)

        ax.set_xlabel('Longitude (deg)')
        ax.set_ylabel('Latitude (deg)')
        ax.set_title(title_name)
        ax.legend(loc='lower left', markerscale=10)

        gl = ax.gridlines(draw_labels=True, linestyle='--', alpha=0.5)
        gl.top_labels = False
        gl.right_labels = False

        plt.tight_layout()
        plt.savefig(os.path.join(output_folder, image_name), dpi=300)
        plt.show()

    else:
        print("没有有效数据")

    print(f"\n处理完成，耗时 {time.time() - start_time:.2f} 秒")