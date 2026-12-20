import datetime
import h5py
import os
import numpy as np
import pandas as pd
import glob
import xarray as xr
import os
import time
from tqdm import tqdm
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature

# GPS 时间的起始时间
gps_epoch = datetime.datetime(1980, 1, 6, 0, 0, 0)

# 文件夹路径
folder_path = 'D:\\fy\\2024-12-25\\'
theta_folder = './datas_fy3e/features'

if not os.path.exists(theta_folder):
    os.makedirs(theta_folder)

snr_threshold = -9999.9
inc_angle_max = 60.0
rx_gain_min = 5.0

for filename in os.listdir(folder_path):
    if filename.endswith('.HDF'):  # 只处理 HDF 文件
        file_path = os.path.join(folder_path, filename)

        try:
            # 打开 HDF 文件并读取时间、经纬度和入射角数据
            with h5py.File(file_path, 'r') as f:
                print(f"文件 {file_path} 中的对象: {list(f.keys())}")  # 打印文件中的对象

                parts = filename.split('_')
                file_identifier = f"{parts[5]}_{parts[6][:]}"  # 例如：2114_RFLG2

                #transmitter 发射器
                #specular 镜面
                #receiver 接收器
                power_analog = f['/DDM/Ddm_raw_data'][:]  # DDM数据, (122,20,N)
                # center_col = power_analog[:, power_analog.shape[1] // 2, :]  # (122,N)
                quality_flag = f['DDM/Ddm_quality_flag'][:]

                sp_delay = f['DDM/Ddm_sp_delay'][:]
                peak_bin_delay_row = f['DDM/Ddm_peak_delay'][:]
                # sp_bin_dopp_col = f['DDM/Ddm_sp_doppler'][:]
                # peak_bin_dopp_col = f['/DDM/Ddm_peak_doppler'][:]
                ddm_snr = f['/DDM/Ddm_sp_snr'][:] # DDM镜面反射点信噪比
                sp_inc_angle = f['/Specular/Sp_inc_angle'][:]  # 信号入射角 (2283,)
                sp_rx_gain = f['/Specular/Sp_antenna_gain'][:]  # 接收天线的增益
                tx_sp_range = f['/Specular/Tx_sp_range'][:]
                rx_sp_range = f['/Specular/Rx_sp_range'][:]
                Rx = f['/Receiver/Rx_vel_x'][:]
                Ry = f['/Receiver/Rx_vel_y'][:]
                Rz = f['/Receiver/Rx_vel_z'][:]
                Tx = f['/Transmitter/Tx_vel_x'][:]
                Ty = f['/Transmitter/Tx_vel_y'][:]
                Tz = f['/Transmitter/Tx_vel_z'][:]
                nbrcs = f['/DDM/Ddm_sp_nbrcs'][:]

                sp_lon = f['/Specular/Sp_lon'][:]  # 镜面反射点经度 (2283,)
                sp_lat = f['/Specular/Sp_lat'][:]  # 镜面反射点纬度 (2283,)
                time = f['/Time/Ddm_time_utc'][:]  # 观测时间 2283
                time = [gps_epoch + datetime.timedelta(seconds=float(t)) for t in time] # 将时间转换为 UTC 时间
                formatted_time = [t.strftime('%Y-%m-%dT%H:%M:%S') for t in time] # 将时间格式化为 ISO 8601 格式



                # 绘制DDM图像
                # N = power_analog.shape[2]
                # if N > 0:
                #     sample_idx = 100
                #     fig, axes = plt.subplots(2, 2, figsize=(10, 8))
                #     for i in range(4):
                #         row, col = i // 2, i % 2
                #         ddm_data = power_analog[:, :, sample_idx]  # (120,20)
                #         im = axes[row, col].imshow(ddm_data.T, cmap='jet', origin='lower', aspect='auto')
                #         axes[row, col].set_xlabel('Delay bin')
                #         axes[row, col].set_ylabel('Doppler bin')
                #
                #     # 为colorbar腾出右侧空间
                #     curr_time = formatted_time[sample_idx]
                #     plt.subplots_adjust(right=0.85)
                #     cbar_ax = fig.add_axes([0.88, 0.15, 0.02, 0.7])
                #     fig.colorbar(im, cax=cbar_ax, orientation='vertical')
                #
                #     plt.suptitle(f'DDM from (Time: {curr_time}) - (sample {sample_idx})')
                #     plt.savefig(os.path.join("./images", f'{filename}_sample{sample_idx}.png'))
                #     plt.close(fig)

            filtered_data = []
            for i in range(len(sp_lat)):
                if quality_flag[i] == 0 and ddm_snr[i]>snr_threshold and sp_delay[i]>snr_threshold and sp_inc_angle[i]<=inc_angle_max and sp_rx_gain[i]>=rx_gain_min:
                    filtered_data.append(f"{formatted_time[i]},{sp_lon[i]},{sp_lat[i]},{sp_delay[i]},{peak_bin_delay_row[i]},{ddm_snr[i]},{sp_inc_angle[i]},{sp_rx_gain[i]},{tx_sp_range[i]},{rx_sp_range[i]},{Rx[i]},{Ry[i]},{Rz[i]},{Tx[i]},{Ty[i]},{Tz[i]}")

            # 只有在有符合条件的数据时才创建输出文件
            if filtered_data:
                base_name = filename.split('_')[4:7]  # 提取特定部分
                output_name = '_'.join(base_name)  # 连接成新的文件名
                output_file = os.path.join(theta_folder, f"{output_name}.txt")
                with open(output_file, "w") as output_f:
                    output_f.write("\n".join(filtered_data) + "\n")
        except (OSError, KeyError) as e:
            print(f"无法读取文件 {file_path}: {e}")

theta_files = glob.glob(os.path.join(theta_folder, '*.txt'))

results = []
for theta_file in theta_files:
    theta_data = pd.read_csv(theta_file, sep=r',', header=None,encoding="gbk")
    results.extend(theta_data.values.tolist())
final_output = pd.DataFrame(results)

theta_folder = r'./datas_fy3e'
save_file = 'features_20241225.csv'
title = 'FY-3E Specular Point Track (2024-12-25)'
image_path = './images/track_with_map_original_20241225.png'

final_output.to_csv(os.path.join(theta_folder, save_file), sep=',', index=False,header=['Time','sp_lon','sp_lat','sp_delay', 'peak_bin_delay_row','ddm_snr','sp_inc_angle','sp_rx_gain','tx_sp_range','rx_sp_range','Rx','Ry','Rz','Tx','Ty','Tz'])

# 可视化
# all_lon = final_output.iloc[:,1]
# all_lat= final_output.iloc[:,2]
#
# fig = plt.figure(figsize=(12, 8))
# ax = plt.axes(projection=ccrs.PlateCarree())
# ax.add_feature(cfeature.COASTLINE, linewidth=0.5)
# ax.add_feature(cfeature.OCEAN, color='lightblue')
# # ax.add_feature(cfeature.LAND, color='lightgray', zorder=1)
# sc = ax.scatter(all_lon,all_lat, s=0.5, c='red', alpha=0.5, marker='.', transform=ccrs.PlateCarree(),
#                 zorder=2)
# ax.set_xlabel('Longitude (deg)')
# ax.set_ylabel('Latitude (deg)')
# ax.set_title(title)
# gl = ax.gridlines(draw_labels=True, linestyle='--', alpha=0.5)
# gl.top_labels = False  # 不显示顶部标签
# gl.right_labels = False  # 不显示右侧标签
#
# plt.tight_layout()
# plt.savefig(os.path.join("", image_path), dpi=300)
# plt.show()

