"""
提取海洋潮汐模型Tide
"""
import pandas as pd
import os
import re
import glob
import csv
from datetime import datetime

#阶段一：提取datas/data_withMSSH里的时间、经纬度，另存为z01_年月日.txt
# 读取CSV文件
# df = pd.read_csv('../datas_cygnss/data_withMSSH_20250930_20250930.csv')
# txt_path = './DTU23/z01.txt'
#
# df['time'] = pd.to_datetime(df['Time'])
# df['year'] = df['time'].dt.year
# df['month'] = df['time'].dt.month
# df['day'] = df['time'].dt.day
# df['hour'] = df['time'].dt.hour
# df['minute'] = df['time'].dt.minute
# df['second'] = df['time'].dt.second
# df['longitude'] = df['sp_lon']
# df['latitude'] = df['sp_lat']
#
# with open(txt_path, 'w') as f:
#     for _, row in df.iterrows():
#         # 格式：年 月 日 时 分 秒  经度  纬度
#         line = f"{row['year']} {row['month']:02d} {row['day']:02d} {row['hour']:02d} {row['minute']:02d} {row['second']:02d}   {row['longitude']:.1f}   {row['latitude']:.1f}\n"
#         f.write(line)
# print("提取完成，已保存到",txt_path)

# 阶段二：调用DTU23/ext.bat，生成datas/z02_年月日_withTide.txt，保存了Tide海洋潮汐高度

#阶段三：提取datas/z02_*_withTide.txt里的海洋潮汐高度，保存为文件datas/data_withMSSHTide_年月日.csv
#匹配原则：根据txt中的日期：year month day hour min sec，经度纬度（小数点后1位）进行匹配
def parse_csv_time(time_str):
    """解析CSV时间字符串，兼容多种格式：
       - 2024-12-31 21:19:34  (横杠分隔)
       - 2024/12/31 1:20:02    (斜杠分隔，小时不补零)
    """
    time_str = time_str.strip()
    formats = (
        '%Y-%m-%d %H:%M:%S',
        '%Y/%m/%d %H:%M:%S',
        '%Y-%m-%d %I:%M:%S',
        '%Y/%m/%d %I:%M:%S',
        '%Y-%m-%dT%H:%M:%S'
    )
    for fmt in formats:
        try:
            return datetime.strptime(time_str, fmt)
        except ValueError:
            continue
    raise ValueError(f"无法解析时间格式: {time_str!r}")

def build_csv_index(csv_path):
    """读取CSV，建立 (年月日时分秒, 经度1位, 纬度1位) -> 行列表 的索引。
    返回 (索引字典, 表头字段名列表)
    """
    csv_index = {}
    fieldnames = None
    with open(csv_path, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        fieldnames = reader.fieldnames
        for row in reader:
            dt = parse_csv_time(row['Time'])
            lon = round(float(row['sp_lon']), 1)
            lat = round(float(row['sp_lat']), 1)
            key = (dt.year, dt.month, dt.day,
                   dt.hour, dt.minute, dt.second, lon, lat)
                   #
            csv_index.setdefault(key, []).append(row)
    return csv_index, fieldnames


def match_and_save(txt_path, csv_index, fieldnames, output_path):
    """遍历TXT，在CSV索引中查找匹配，将潮汐值合并后写入新CSV。
    返回 (匹配数, TXT总行数, 未匹配行号列表)
    """
    # 输出列：CSV原有列 + 潮汐值 + ssh_tide(sea_level与tide之和)
    out_fieldnames = list(fieldnames) + ['tide', 'ssh_tide']

    matched_count = 0
    txt_total = 0
    unmatched_lines = []

    with open(txt_path, 'r', encoding='utf-8') as f_in, \
         open(output_path, 'w', encoding='utf-8', newline='') as f_out:

        writer = csv.DictWriter(f_out, fieldnames=out_fieldnames)
        writer.writeheader()

        for line_num, line in enumerate(f_in, 1):
            parts = line.split()
            if len(parts) < 9:
                continue
            txt_total += 1

            year, month, day = int(parts[0]), int(parts[1]), int(parts[2])
            hour, minute, second = int(parts[3]), int(parts[4]), int(parts[5])
            lon_raw = float(parts[6])
            lat_raw = float(parts[7])
            tide = parts[8]

            lon = round(lon_raw, 1)
            lat = round(lat_raw, 1)

            key = (year, month, day, hour, minute, second, lon, lat)

            if key in csv_index:
                for row in csv_index[key]:
                    # 合并：在CSV行基础上追加潮汐值和ssh_tide
                    merged = dict(row)
                    merged['tide'] = tide
                    merged['ssh_tide'] = float(row['sea_level']) + float(tide)
                    writer.writerow(merged)
                    matched_count += 1
            else:
                unmatched_lines.append(line_num)

    print(f"匹配完成：TXT共 {txt_total} 行，匹配到 {matched_count} 条CSV记录")
    if unmatched_lines:
        print(f"未匹配 {len(unmatched_lines)} 行，行号: {unmatched_lines[:20]}"
              f"{'...' if len(unmatched_lines) > 20 else ''}")
    else:
        print("全部匹配成功，无遗漏。")
    print(f"结果已保存至: {output_path}")

    return matched_count, txt_total, unmatched_lines
#
# 阶段三
if __name__ == "__main__":
    txt_path = '../datas_cygnss/z02_withTide.txt'
    csv_path = '../datas_cygnss/data_withMSSH_20250930_20250930.csv'
    output_path = '../datas_cygnss/data_withMSSHTide_20250930_20250930.csv'

    print("正在构建CSV索引...")
    csv_index, fieldnames = build_csv_index(csv_path)
    print(f"CSV索引构建完成，共 {len(csv_index)} 个唯一键\n")

    print("开始匹配并合并...\n")
    match_and_save(txt_path, csv_index, fieldnames, output_path)

