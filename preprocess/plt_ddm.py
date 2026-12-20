import numpy as np
import xarray as xr
import os
import time
from tqdm import tqdm  # 用于显示进度条
import matplotlib.pyplot as plt
from datetime import datetime
import pandas as pd

if __name__ == "__main__":
    # 记录开始时间
    start_time = time.time()

    # 配置参数
    nc_folder_path = 'D:\\cygnss\\2024-12-31'
    output_folder = './images'
    ddm_channels = range(4)  # 4个DDM通道
    all_samples = []  # 用于存储所有样本行

    # 获取文件列表并添加进度条
    nc_files = [f for f in os.listdir(nc_folder_path) if f.endswith('.nc')]

    # 使用tqdm显示处理进度
    for nc_file in tqdm(nc_files, desc="处理NC文件"):
        file_path = os.path.join(nc_folder_path, nc_file)

        try:
            # 打开数据集
            with xr.open_dataset(file_path) as ds:
                # 一次性加载所需变量
                power_analog = ds['power_analog'].values #[172286,4,17,11]
                sp_inc_angle = ds['sp_inc_angle'].values #[172286,4]
                sp_lat = ds['sp_lat'].values   #[172286,4]
                sp_lon = ds['sp_lon'].values  #[172286,4]
                sp_rx_gain = ds['sp_rx_gain'].values  #[172286,4]
                sc_alt = ds['sc_alt'].values  #(172286,)
                brcs_delay = ds['brcs_ddm_sp_bin_delay_row'].values #[172286,4]
                ddm_snr = ds['ddm_snr'].values  #[172286,4]
                sc_pos_x = ds['sc_pos_x'].values #(172286,)
                sc_pos_y = ds['sc_pos_y'].values #(172286,)
                sc_pos_z = ds['sc_pos_z'].values #(172286,)
                sc_vel_x = ds['sc_vel_x'].values #(172286,)
                sc_vel_y = ds['sc_vel_y'].values #(172286,)
                sc_vel_z = ds['sc_vel_z'].values #(172286,)
                add_range_to_sp = ds['add_range_to_sp'].values  #[172286,4]
                rx_to_sp_range = ds['rx_to_sp_range'].values  #[172286,4]
                tx_to_sp_range = ds['tx_to_sp_range'].values #[172286,4]
                tx_pos_x = ds['tx_pos_x'].values #[172286,4]
                tx_pos_y = ds['tx_pos_y'].values #[172286,4]
                tx_pos_z = ds['tx_pos_z'].values #[172286,4]
                sp_pos_x = ds['sp_pos_x'].values #[172286,4]
                sp_pos_y = ds['sp_pos_y'].values #[172286,4]
                sp_pos_z = ds['sp_pos_z'].values #[172286,4]
                ddm_time = ds['ddm_timestamp_utc'].values  #(172286,)

                # N = power_analog.shape[0]
                # if N > 0:
                #     sample_idx = 50000
                #     fig, axes = plt.subplots(2, 2, figsize=(10, 8))
                #     for i, ddm in enumerate(ddm_channels):
                #         row, col = i // 2, i % 2
                #         ddm_data = power_analog[sample_idx, ddm, :, :]  # (17,11)
                #         im = axes[row, col].imshow(ddm_data.T, cmap='jet', origin='lower', aspect='auto')
                #         axes[row, col].set_title(f'Channel {ddm}')
                #         axes[row, col].set_xlabel('Delay bin')
                #         axes[row, col].set_ylabel('Doppler bin')
                #
                #     # 为colorbar腾出右侧空间
                #     curr_time = ddm_time[sample_idx]
                #     plt.subplots_adjust(right=0.85)
                #     cbar_ax = fig.add_axes([0.88, 0.15, 0.02, 0.7])
                #     fig.colorbar(im, cax=cbar_ax, orientation='vertical')
                #
                #     plt.suptitle(f'DDM from (Time: {curr_time}) - (sample {sample_idx})')
                #     plt.savefig(os.path.join(output_folder, f'{nc_file}_ddm_sample{sample_idx}.png'))
                #     plt.close(fig)

                #绘制时间上连续的DDM图
                sample_indices = range(8)
                n_samples = len(sample_indices)
                n_cols = 4
                n_rows = (n_samples + n_cols - 1) // n_cols  # 向上取整

                fig, axes = plt.subplots(n_rows, n_cols, figsize=(12, 3 * n_rows))
                # 确保axes为一维数组
                if n_rows == 1:
                    axes = [axes]
                if n_cols == 1:
                    axes = [[ax] for ax in axes]
                axes_flat = [ax for row in axes for ax in row]

                channel_idx = 0  # 通道1

                for idx, sample_idx in enumerate(sample_indices):
                    ax = axes_flat[idx]
                    ddm_data = power_analog[sample_idx, channel_idx, :, :]  # (17, 11)
                    im = ax.imshow(ddm_data.T, cmap='jet', origin='lower', aspect='auto')
                    cur_time = ddm_time[sample_idx]
                    ts = pd.Timestamp(cur_time)
                    time_str = ts.strftime('%H:%M:%S.%f')  # 含微秒

                    ax.set_title(f't={time_str}')
                    ax.set_xlabel('Delay bin')
                    ax.set_ylabel('Doppler bin')

                # 隐藏多余的子图
                for idx in range(n_samples, len(axes_flat)):
                    axes_flat[idx].axis('off')

                plt.subplots_adjust(right=0.85, hspace=0.5)
                cbar_ax = fig.add_axes([0.88, 0.15, 0.02, 0.7])
                fig.colorbar(im, cax=cbar_ax, orientation='vertical')

                plt.suptitle(f'Channel 0 DDM (consecutive samples)')
                # plt.savefig(os.path.join(output_folder, f'{nc_file}_channel0_8samples.png'))
                save_path = os.path.join(output_folder, f'{nc_file}_channel0_8samples.eps')
                plt.savefig(save_path, format='eps', dpi=600)
                plt.close(fig)

                # 处理每个通道
                # for ddm in ddm_channels:
                #     slice_data = power_analog[:, ddm, :, :]
                #     center_col = slice_data[:, slice_data.shape[1] // 2]
                #     rows = np.hstack([
                #         center_col,
                #         sp_inc_angle[:, ddm].reshape(-1,1),
                #         sp_lat[:, ddm].reshape(-1,1),
                #         sp_lon[:, ddm].reshape(-1,1),
                #         sp_rx_gain[:, ddm].reshape(-1,1),
                #         brcs_delay[:, ddm].reshape(-1,1),
                #         ddm_snr[:, ddm].reshape(-1,1),
                #         add_range_to_sp[:, ddm].reshape(-1,1),
                #         rx_to_sp_range[:, ddm].reshape(-1,1),
                #         tx_to_sp_range[:, ddm].reshape(-1,1),
                #         sp_pos_x[:, ddm].reshape(-1,1),
                #         sp_pos_y[:, ddm].reshape(-1,1),
                #         sp_pos_z[:, ddm].reshape(-1,1),
                #         sc_vel_x.reshape(-1, 1),
                #         sc_vel_y.reshape(-1, 1),
                #         sc_vel_z.reshape(-1, 1)
                #     ])
                #     all_samples.append(rows)


        except Exception as e:
            print(f"处理文件{nc_file}时出错: {e}")
            continue

    # 保存结果
    # if all_samples:
    #     final_data = np.vstack(all_samples)
    #     np.savetxt(os.path.join(output_folder, 'data.csv'), final_data, delimiter=',', fmt='%.2f')
    #     print(f"总样本数: {final_data.shape[0]}, 特征维度: {final_data.shape[1]}")
    # else:
    #     print("没有有效数据")

    print(f"处理完成，耗时 {time.time() - start_time:.2f} 秒")
