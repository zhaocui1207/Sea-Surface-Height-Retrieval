import datetime
import h5py
import os
import numpy as np
import pandas as pd
import glob

# GPS 时间的起始时间
gps_epoch = datetime.datetime(1980, 1, 6, 0, 0, 0)

# 文件夹路径
folder_path = 'D:\\fy\\2024-12-25\\'
theta_folder = './datas_fy3e'

if not os.path.exists(theta_folder):
    os.makedirs(theta_folder)

snr_threshold = -9999.9
inc_angle_max = 60.0
rx_gain_min = 5.0


# ============================================================
# DDM 预处理：对数变换 + 噪声扣除 + 归一化
# ============================================================
def preprocess_ddm(power_analog):
    """
    power_analog: (122, 20) 原始线性功率值
    返回: (122, 20) 处理后的图像，范围 [0, 1]
    """
    # 1. 对数变换（压缩动态范围）
    ddm_log = 10 * np.log10(np.maximum(power_analog, 1e-10))

    # 2. 噪声基底估计（取前 5 个延迟单元，通常仅含噪声）
    noise_floor = np.mean(ddm_log[:5, :])
    ddm_log = ddm_log - noise_floor

    # 3. 裁剪负值（噪声以下置零）
    ddm_log = np.maximum(ddm_log, 0)

    # 4. 归一化到 [0, 1]
    ddm_max = ddm_log.max()
    if ddm_max > 0:
        ddm_log = ddm_log / ddm_max

    return ddm_log.astype(np.float32)


# ============================================================
# 全局列表：收集所有样本
# ============================================================
all_ddm = []       # DDM 图像
all_scalar = []    # 13 维标量特征
all_time = []      # 时间
all_lon = []       # 镜点经度
all_lat = []       # 镜点纬度


# ============================================================
# 遍历 HDF 文件
# ============================================================
for filename in os.listdir(folder_path):
    if filename.endswith('.HDF'):
        file_path = os.path.join(folder_path, filename)

        try:
            with h5py.File(file_path, 'r') as f:
                parts = filename.split('_')
                file_identifier = f"{parts[5]}_{parts[6][:]}"

                # DDM 原始数据: (122, 20, N)
                power_analog = f['/DDM/Ddm_raw_data'][:]
                quality_flag = f['DDM/Ddm_quality_flag'][:]
                sp_delay = f['DDM/Ddm_sp_delay'][:]
                peak_bin_delay_row = f['DDM/Ddm_peak_delay'][:]
                ddm_snr = f['/DDM/Ddm_sp_snr'][:]
                sp_inc_angle = f['/Specular/Sp_inc_angle'][:]
                sp_rx_gain = f['/Specular/Sp_antenna_gain'][:]
                tx_sp_range = f['/Specular/Tx_sp_range'][:]
                rx_sp_range = f['/Specular/Rx_sp_range'][:]
                Rx = f['/Receiver/Rx_vel_x'][:]
                Ry = f['/Receiver/Rx_vel_y'][:]
                Rz = f['/Receiver/Rx_vel_z'][:]
                Tx = f['/Transmitter/Tx_vel_x'][:]
                Ty = f['/Transmitter/Tx_vel_y'][:]
                Tz = f['/Transmitter/Tx_vel_z'][:]
                nbrcs = f['/DDM/Ddm_sp_nbrcs'][:]
                sp_lon = f['/Specular/Sp_lon'][:]
                sp_lat = f['/Specular/Sp_lat'][:]
                time = f['/Time/Ddm_time_utc'][:]

                time = [gps_epoch + datetime.timedelta(seconds=float(t)) for t in time]
                formatted_time = [t.strftime('%Y-%m-%dT%H:%M:%S') for t in time]

            # ============================================================
            # 逐样本处理：对每个符合条件的样本提取 DDM 和标量特征
            # ============================================================
            for i in range(len(sp_lat)):
                if (quality_flag[i] == 0 and
                    ddm_snr[i] > snr_threshold and
                    sp_delay[i] > snr_threshold and
                    sp_inc_angle[i] <= inc_angle_max and
                    sp_rx_gain[i] >= rx_gain_min):

                    # ---- 1. DDM 预处理 ----
                    ddm_raw = power_analog[:, :, i]     # (122, 20)
                    ddm_processed = preprocess_ddm(ddm_raw)
                    all_ddm.append(ddm_processed)

                    # ---- 2. 标量特征（13 维）----
                    scalar = [
                        sp_delay[i], peak_bin_delay_row[i], ddm_snr[i],
                        sp_inc_angle[i], sp_rx_gain[i], tx_sp_range[i], rx_sp_range[i],
                        Rx[i], Ry[i], Rz[i], Tx[i], Ty[i], Tz[i]
                    ]
                    all_scalar.append(scalar)

                    # ---- 3. 时间与位置 ----
                    all_time.append(formatted_time[i])
                    all_lon.append(sp_lon[i])
                    all_lat.append(sp_lat[i])

        except (OSError, KeyError) as e:
            print(f"无法读取文件 {file_path}: {e}")


# ============================================================
# 保存为 npz 文件
# ============================================================
all_ddm = np.array(all_ddm, dtype=np.float32)        # (N, 122, 20)
all_scalar = np.array(all_scalar, dtype=np.float32)  # (N, 13)
all_time = np.array(all_time)
all_lon = np.array(all_lon, dtype=np.float32)
all_lat = np.array(all_lat, dtype=np.float32)

save_path = os.path.join(theta_folder, 'fy3e_dataset_20241225.npz')
np.savez_compressed(
    save_path,
    ddm=all_ddm,
    scalar=all_scalar,
    time=all_time,
    lon=all_lon,
    lat=all_lat
)

print(f"\n已保存 {len(all_ddm)} 条样本到 {save_path}")
print(f"DDM 形状:   {all_ddm.shape}")
print(f"标量形状:   {all_scalar.shape}")