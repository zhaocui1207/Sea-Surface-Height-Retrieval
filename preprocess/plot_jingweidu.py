import os
import numpy as np
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature

# 1. 读取 output_z01.txt 文件
file_path = './DTU23/z01_20241231.txt'  # 请根据实际路径调整

lon_list = []
lat_list = []

with open(file_path, 'r') as f:
    for line in f:
        line = line.strip()
        if not line:
            continue
        parts = line.split()
        # 格式：年 月 日 时 分 秒  经度  纬度
        if len(parts) >= 8:
            lon = float(parts[6])
            lat = float(parts[7])
            lon_list.append(lon)
            lat_list.append(lat)

all_lon = np.array(lon_list)
all_lat = np.array(lat_list)

# 2. 绘制散点图
output_folder = '../'  # 图片保存目录，可修改
fig = plt.figure(figsize=(12, 8))
ax = plt.axes(projection=ccrs.PlateCarree())

# 添加地图要素
ax.add_feature(cfeature.OCEAN, color='lightblue')
ax.add_feature(cfeature.LAND, color='lightgray', zorder=1)
ax.add_feature(cfeature.COASTLINE, linewidth=0.5)

# 绘制散点
sc = ax.scatter(all_lon, all_lat, s=0.5, c='blue', alpha=0.5, marker='.',
                transform=ccrs.PlateCarree(), zorder=2)

# 设置坐标轴标签和标题
ax.set_xlabel('Longitude (deg)')
ax.set_ylabel('Latitude (deg)')
ax.set_title('CYGNSS Specular Point Track (from output_z01.txt)')

# 网格线
gl = ax.gridlines(draw_labels=True, linestyle='--', alpha=0.5)
gl.top_labels = False
gl.right_labels = False

# 自动调整地图范围（可选）
# 如果数据范围较小，可设置 set_extent 来聚焦
# 例如：ax.set_extent([all_lon.min()-5, all_lon.max()+5, all_lat.min()-5, all_lat.max()+5], crs=ccrs.PlateCarree())

plt.tight_layout()
# 保存图片
os.makedirs(output_folder, exist_ok=True)
save_path = os.path.join(output_folder, 'track_with_map.png')
plt.savefig(save_path, dpi=300)
plt.show()

print(f"散点图已保存至: {save_path}")