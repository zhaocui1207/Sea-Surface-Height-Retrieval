import csv


def merge_csv(file_list, output_file):
    """
    合并多个具有相同表头的 CSV 文件。

    参数:
        file_list (list): 输入文件名列表（按顺序合并）
        output_file (str): 输出文件名
    """
    if not file_list:
        print("文件列表为空，无需合并。")
        return

    try:
        with open(output_file, 'w', newline='', encoding='utf-8') as out_f:
            writer = csv.writer(out_f)
            header_written = False

            for filename in file_list:
                try:
                    with open(filename, 'r', newline='', encoding='utf-8') as in_f:
                        reader = csv.reader(in_f)
                        header = next(reader)  # 读取表头

                        # 如果是第一个文件，写入表头
                        if not header_written:
                            writer.writerow(header)
                            header_written = True

                        # 写入数据行
                        for row in reader:
                            writer.writerow(row)

                except FileNotFoundError:
                    print(f"警告: 文件 '{filename}' 不存在，已跳过。")
                except Exception as e:
                    print(f"处理文件 '{filename}' 时出错: {e}")

    except Exception as e:
        print(f"无法创建输出文件 '{output_file}': {e}")


if __name__ == "__main__":
    # 要合并的文件列表（按顺序）
    input_files = ["data_withMSSHTide_20241226.csv","data_withMSSHTide_20241227.csv","data_withMSSHTide_20241228.csv","data_withMSSHTide_20241229.csv", "data_withMSSHTide_20241230.csv", "data_withMSSHTide_20241231.csv"]
    output_file = "fy3e_data_withMSSHTide.csv"

    merge_csv(input_files, output_file)
    print(f"合并完成，结果已保存至 {output_file}")