import os
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from scipy.signal import savgol_filter
from test_1_0620 import read_csv_to_numpy, plot_wafermap  # 假设你已定义好这两个函数
import shutil
def get_MZI_response_time_Data(file_path, subdie_index):
    """
    获取MZI数据      电压点个数 V_point_num
    MZI1: 电压0:0.1:10 V, 101
    MZI2: 电压0:0.1:10 V, 101

    波长个数 wavelength_num: 11

    返回数据: (numpy)
    Pout_array: (V_point_num, wavelength_num) 每个波长一列数据
    V_array: (V_point_num, wavelength_num) 每个波长一列数据
    I_array: (V_point_num, wavelength_num) 每个波长一列数据

    """
    if subdie_index not in [1, 2]:
        raise ValueError("Invalid subdie index. Valid indices are 1, 2.")

    columns = ['Pin(dBm)', 'WL(nm)', 'Vpp(V)', 'Freq(Hz)', 'Trising(s)', 'Tfalling(s)']
    data = read_csv_to_numpy(file_path, columns)
    Freq = data[:, 3]
    Trise = data[:, 4]
    Tfall = data[:, 5]
    return Freq, Trise, Tfall

def response_time_rawdata(file_path):
    """
    从CSV文件第22行开始读取第一列和第二列数据。
    """
    df = pd.read_csv(file_path, skiprows=21, header=None)
    column1 = df.iloc[:, 0].to_numpy()
    column2 = df.iloc[:, 1].to_numpy()
    return column1, column2


def find_local_extremum(data, start_idx, end_idx, mode='max'):
    """
    在指定范围内查找局部极值点（极大值或极小值）

    Args:
        data: 一维数组
        start_idx: 起始索引
        end_idx: 结束索引
        mode: 'max' 或 'min'

    Returns:
        极值点在原始数组中的索引 or None
    """
    if start_idx >= end_idx:
        return None

    segment = data[start_idx:end_idx]
    if mode == 'max':
        idx_in_segment = np.argmax(segment)
    elif mode == 'min':
        idx_in_segment = np.argmin(segment)
    else:
        raise ValueError("mode 必须是 'max' 或 'min'")
    return start_idx + idx_in_segment


def find_threshold_crossing(time, voltage, threshold, search_start, search_end):
    """
    查找电压首次越过阈值的时间点（线性插值）

    Args:
        time: 时间数组
        voltage: 电压数组
        threshold: 阈值
        search_start: 搜索起始索引
        search_end: 搜索结束索引

    Returns:
        (time, voltage) 或者 (None, None)
    """
    for i in range(search_start, search_end):
        if (voltage[i - 1] < threshold <= voltage[i]) or (voltage[i - 1] > threshold >= voltage[i]):
            t = time[i - 1] + (threshold - voltage[i - 1]) * (time[i] - time[i - 1]) / (voltage[i] - voltage[i - 1])
            return t, threshold
    return None, None


def detect_edges(column1, column2):
    """
    检测上升沿/下降沿关键点及 rise/fall time

    Returns:
        dict 包含：
        - min_point: 最低点
        - rising_max_point: 上升最大点
        - falling_max_point: 下降最大点
        - rising_edge_time: 上升时间
        - falling_edge_time: 下降时间
    """
    result = {
        'min_point': None,
        'rising_max_point': None,
        'falling_max_point': None,
        'rising_edge_time': None,
        'falling_edge_time': None
    }

    # 平滑数据
    column2_smooth = savgol_filter(column2, window_length=51, polyorder=3)

    # 找最低点
    min_idx = find_local_extremum(column2_smooth, 0, len(column2), mode='min')
    if min_idx is None:
        return result
    result['min_point'] = (column1[min_idx], column2[min_idx])

    # 找上升最大点（右侧）
    max_rise_idx = find_local_extremum(column2_smooth, min_idx, min(len(column2), min_idx + 5000), mode='max')
    if max_rise_idx is not None:
        result['rising_max_point'] = (column1[max_rise_idx], column2[max_rise_idx])

        # 计算 rise time
        delta_v = column2[max_rise_idx] - column2[min_idx]
        t10, v10 = find_threshold_crossing(column1, column2, column2[min_idx] + 0.1 * delta_v, min_idx, max_rise_idx)
        t90, v90 = find_threshold_crossing(column1, column2, column2[min_idx] + 0.9 * delta_v, min_idx, max_rise_idx)
        if t10 is not None and t90 is not None:
            result['rising_edge_time'] = t90 - t10

    # 找下降最大点（左侧）
    max_fall_idx = find_local_extremum(column2_smooth, max(0, min_idx - 5000), min_idx, mode='max')
    if max_fall_idx is not None:
        result['falling_max_point'] = (column1[max_fall_idx], column2[max_fall_idx])

        # 计算 fall time
        delta_v = column2[max_fall_idx] - column2[min_idx]
        t90_fall, v90_fall = find_threshold_crossing(column1, column2, column2[max_fall_idx] - 0.1 * delta_v, max_fall_idx, min_idx)
        t10_fall, v10_fall = find_threshold_crossing(column1, column2, column2[max_fall_idx] - 0.9 * delta_v, max_fall_idx, min_idx)
        if t90_fall is not None and t10_fall is not None:
            result['falling_edge_time'] = t10_fall - t90_fall

    return result


def plot_and_save(column1, column2, save_path, filename, result):
    """
    绘图并保存结果

    Args:
        column1: 时间数据
        column2: 电压数据
        save_path: 保存路径
        filename: 文件名
        result: detect_edges 返回的结果
    """
    os.makedirs(save_path, exist_ok=True)

    plt.figure(figsize=(10, 6))
    plt.scatter(column1, column2, c='blue', s=10, alpha=0.7, label='Raw Data')

    # if result['min_point']:
    #     plt.scatter(*result['min_point'], color='red', s=80, label='Minimum Point')
    #     plt.text(result['min_point'][0], result['min_point'][1],
    #              f'Min: ({result["min_point"][0]:.2e}, {result["min_point"][1]:.2e})',
    #              fontsize=10, color='red')
    #
    # if result['rising_max_point']:
    #     plt.scatter(*result['rising_max_point'], color='green', s=80, label='Rising Max')
    #     plt.text(result['rising_max_point'][0], result['rising_max_point'][1],
    #              f'Rise Max: ({result["rising_max_point"][0]:.2e}, {result["rising_max_point"][1]:.2e})',
    #              fontsize=10, color='green')
    #
    # if result['falling_max_point']:
    #     plt.scatter(*result['falling_max_point'], color='purple', s=80, label='Falling Max')
    #     plt.text(result['falling_max_point'][0], result['falling_max_point'][1],
    #              f'Fall Max: ({result["falling_max_point"][0]:.2e}, {result["falling_max_point"][1]:.2e})',
    #              fontsize=10, color='purple')
    #
    # if result['rising_edge_time'] is not None:
    #     plt.text(0.5, 0.90,
    #              f'Rising Time: {result["rising_edge_time"]:.2e} s',
    #              transform=plt.gca().transAxes, fontsize=12, ha='center', color='orange')
    #
    # if result['falling_edge_time'] is not None:
    #     plt.text(0.5, 0.85,
    #              f'Falling Time: {result["falling_edge_time"]:.2e} s',
    #              transform=plt.gca().transAxes, fontsize=12, ha='center', color='cyan')

    plt.xlabel('Time (s)')
    plt.ylabel('Voltage (V)')
    plt.title(f'{filename}')
    plt.legend()
    plt.tight_layout()

    full_save_path = os.path.join(save_path, filename)
    plt.savefig(full_save_path, dpi=300, bbox_inches='tight')
    plt.close()

    print(f"图已保存至: {full_save_path}")
    return result


def main():
    wafer_idx = 1
    base_dir = './test_3_plot'
    # # 所有目标目录一次性创建
    # os.makedirs(os.path.join(base_dir, 'Trise'), exist_ok=True)
    # os.makedirs(os.path.join(base_dir, 'Tfall'), exist_ok=True)
    # for subdie in [1, 2]:
    #     os.makedirs(os.path.join(base_dir, 'by_subdie', f'subdie{subdie}'), exist_ok=True)

    save_path = os.path.join(base_dir, f'wafer{wafer_idx}')
    # os.makedirs(save_path, exist_ok=True)

    missing_files = []
    # 存储所有结果，格式为 { freq: [26个Die的Trise值] }
    all_results_by_freq = {}
    results = []  # 存储所有结果用于后续分析
    all_trise_by_subdie_freq = {}
    all_tfall_by_subdie_freq = {}


    for die_index in range(1, 27):
        for subdie_index in range(1, 3):

            test_name = 'Test3_MZISpeed1'
            if wafer_idx == 1:
                MZI_file_path = f'./wafer_test_data/wafer_{wafer_idx}_test_3/IY0KDBG/{test_name}/{die_index}-{subdie_index}.csv'
                image_source_dir = f'./wafer_test_data/wafer_{wafer_idx}_test_3/IY0KDBG/Test3_MZISpeed1/'
                file_1k = f'./wafer_test_data/wafer_{wafer_idx}_test_3/IY0KDBG/{test_name}/{die_index}-{subdie_index}_Freq=1E3.csv'
                file_2k = f'./wafer_test_data/wafer_{wafer_idx}_test_3/IY0KDBG/{test_name}/{die_index}-{subdie_index}_Freq=2E3.csv'
                file_5k = f'./wafer_test_data/wafer_{wafer_idx}_test_3/IY0KDBG/{test_name}/{die_index}-{subdie_index}_Freq=5E3.csv'
                file_10k = f'./wafer_test_data/wafer_{wafer_idx}_test_3/IY0KDBG/{test_name}/{die_index}-{subdie_index}_Freq=10E3.csv'
                file_20k = f'./wafer_test_data/wafer_{wafer_idx}_test_3/IY0KDBG/{test_name}/{die_index}-{subdie_index}_Freq=20E3.csv'
            else:
                MZI_file_path = f'./wafer_test_data/wafer_{wafer_idx}_test_3/IZ0KIQG/{test_name}/{die_index}-{subdie_index}.csv'
                image_source_dir = f'./wafer_test_data/wafer_{wafer_idx}_test_3/IZ0KIQG/Test3_MZISpeed1/'
                file_1k = f'./wafer_test_data/wafer_{wafer_idx}_test_3/IZ0KIQG/{test_name}/{die_index}-{subdie_index}_Freq=1E3.csv'
                file_2k = f'./wafer_test_data/wafer_{wafer_idx}_test_3/IZ0KIQG/{test_name}/{die_index}-{subdie_index}_Freq=2E3.csv'
                file_5k = f'./wafer_test_data/wafer_{wafer_idx}_test_3/IZ0KIQG/{test_name}/{die_index}-{subdie_index}_Freq=5E3.csv'
                file_10k = f'./wafer_test_data/wafer_{wafer_idx}_test_3/IZ0KIQG/{test_name}/{die_index}-{subdie_index}_Freq=10E3.csv'
                file_20k = f'./wafer_test_data/wafer_{wafer_idx}_test_3/IZ0KIQG/{test_name}/{die_index}-{subdie_index}_Freq=20E3.csv'
            if not os.path.exists(MZI_file_path):
                missing_files.append(f'{die_index}-{subdie_index}.csv')
                continue



            Freq, Trise, Tfall = get_MZI_response_time_Data(file_path=MZI_file_path,
                                                                 subdie_index=subdie_index)

            # 遍历每个频率并保存 Trise / Tfall
            for i in range(len(Freq)):
                freq = Freq[i]
                trise = Trise[i]
                tfall = Tfall[i]

                key_trise = ('trise', subdie_index, freq)
                key_tfall = ('tfall', subdie_index, freq)

                if key_trise not in all_trise_by_subdie_freq:
                    all_trise_by_subdie_freq[key_trise] = []
                if key_tfall not in all_tfall_by_subdie_freq:
                    all_tfall_by_subdie_freq[key_tfall] = []

                all_trise_by_subdie_freq[key_trise].append(trise)
                all_tfall_by_subdie_freq[key_tfall].append(tfall)

            # print(f'{die_index}-{subdie_index}:')
            # print(f'Freq:{Freq}')
            # print(Trise)
            # print(Tfall)
            # print()
            # 读取数据
            freq_1k_col1, freq_1k_col2 = response_time_rawdata(file_1k)
            freq_2k_col1, freq_2k_col2 = response_time_rawdata(file_2k)
            freq_5k_col1, freq_5k_col2 = response_time_rawdata(file_5k)
            freq_10k_col1, freq_10k_col2 = response_time_rawdata(file_10k)
            freq_20k_col1, freq_20k_col2 = response_time_rawdata(file_20k)

            # 构建当前 die 的专属目录
            current_save_path = os.path.join(save_path, 'Test3_MZISpeed0', f'die{die_index}')
            os.makedirs(current_save_path, exist_ok=True)

            # 要查找的图像名前缀（根据 die 和 subdie 索引构建）
            image_prefix = f'{die_index}-{subdie_index}_Freq='

            # 查找并复制该 die-subdie 对应的所有图像
            if os.path.exists(image_source_dir):
                for img_file in os.listdir(image_source_dir):
                    if img_file.startswith(image_prefix) and img_file.endswith('.png'):
                        src_img_path = os.path.join(image_source_dir, img_file)
                        new_filename = f'wafer{wafer_idx}_{img_file}'
                        dest_img_path = os.path.join(current_save_path, new_filename)
                        shutil.copy(src_img_path, dest_img_path)
                        print(f"已复制图像: {src_img_path} -> {dest_img_path}")
            else:
                print(f"警告：图像源目录不存在: {image_source_dir}")

            # 处理 kHz 数据
            result_1k = detect_edges(freq_1k_col1, freq_1k_col2)
            plot_and_save(freq_1k_col1, freq_1k_col2, current_save_path,
                          filename=f'wafer{wafer_idx}_die{die_index}_MZI{subdie_index}_1kHz.png',
                          result=result_1k)

            result_2k = detect_edges(freq_2k_col1, freq_2k_col2)
            plot_and_save(freq_2k_col1, freq_2k_col2, current_save_path,
                          filename=f'wafer{wafer_idx}_die{die_index}_MZI{subdie_index}_2kHz.png',
                          result=result_2k)

            result_5k = detect_edges(freq_5k_col1, freq_5k_col2)
            plot_and_save(freq_5k_col1, freq_5k_col2, current_save_path,
                          filename=f'wafer{wafer_idx}_die{die_index}_MZI{subdie_index}_5kHz.png',
                          result=result_5k
                          )

            result_10k = detect_edges(freq_10k_col1, freq_10k_col2)
            plot_and_save(freq_10k_col1, freq_10k_col2, current_save_path,
                          filename=f'wafer{wafer_idx}_die{die_index}_MZI{subdie_index}_10kHz.png',
                          result=result_10k
                          )
            result_20k = detect_edges(freq_20k_col1, freq_20k_col2)
            plot_and_save(freq_20k_col1, freq_20k_col2, current_save_path,
                          filename=f'wafer{wafer_idx}_die{die_index}_MZI{subdie_index}_20kHz.png',
                          result=result_20k
                          )
    #         results.append({
    #             'chip': f'{die_index}-{subdie_index}',
    #             '1k_rise': result_50k['rising_edge_time'],
    #             '1k_fall': result_50k['falling_edge_time'],
    #
    #         })
    #         results.append({
    #             'chip': f'{die_index}-{subdie_index}',
    #             '50k_rise': result_50k['rising_edge_time'],
    #             '50k_fall': result_50k['falling_edge_time'],
    #             '100k_rise': result_100k['rising_edge_time'],
    #             '100k_fall': result_100k['falling_edge_time']
    #         })
    # # 可选：输出一个汇总 CSV
    # result_df = pd.DataFrame(results)
    # result_df.to_csv(os.path.join(base_dir, f'test3_results_wafer_{wafer_idx}.csv'), index=False)

    if missing_files:
        print("未找到以下文件:")
        for f in missing_files:
            print(f)

    # === Trise wafermap ===
    for (tag, subdie, freq), data_list in all_trise_by_subdie_freq.items():
        if len(data_list) != 26:
            print(f"跳过 {tag} subdie={subdie}, freq={freq}: 数据长度不等于26（实际为{len(data_list)}）")
            continue
        data_list_in_us = [x * 1e6 for x in data_list]  # s -> ns
        # 第一次：保存到 Trise 文件夹
        plot_wafermap(
            data_matrix=data_list_in_us,
            base_dir=os.path.join(save_path, 'Trise'),
            wafer_idx=wafer_idx,
            cbar_label="Trise (μs)",
            title_prefix=f"Trise(μs) at {freq / 1e3:.0f}kHz MZI {subdie}",
            value_format=".1f",
            cmap='Blues',
            vmin=10,
            vmax=90,
            save_name=f'wafer{wafer_idx}_MZI{subdie}_{int(freq / 1e3)}kHz_Trise_wafermap',
            unit="μs"
        )

        # 第二次：保存到 by_subdie/subdieX 文件夹
        plot_wafermap(
            data_matrix=data_list_in_us,
            base_dir=os.path.join(save_path, f'MZI{subdie}'),
            wafer_idx=wafer_idx,
            cbar_label="Trise (μs)",
            title_prefix=f"Trise(μs) at {freq / 1e3:.0f}kHz MZI {subdie}",
            value_format=".1f",
            cmap='Blues',
            vmin=10,
            vmax=90,
            save_name=f'wafer{wafer_idx}_MZI{subdie}_{int(freq / 1e3)}kHz_Trise_wafermap',
            unit="μs"
        )

    # === Tfall wafermap ===
    for (tag, subdie, freq), data_list in all_tfall_by_subdie_freq.items():
        if len(data_list) != 26:
            print(f"跳过 {tag} subdie={subdie}, freq={freq}: 数据长度不等于26（实际为{len(data_list)}）")
            continue
        data_list_in_us = [x * 1e6 for x in data_list]
        # 第一次：保存到 Tfall 文件夹
        plot_wafermap(
            data_matrix=data_list_in_us,
            base_dir=os.path.join(save_path,  'Tfall'),
            wafer_idx=wafer_idx,
            cbar_label="Tfall (μs)",
            title_prefix=f"Tfall(μs) at {freq / 1e3:.0f}kHz MZI {subdie}",
            value_format=".1f",
            cmap='Blues',
            vmin=10,
            vmax=90,
            save_name=f'wafer{wafer_idx}_MZI{subdie}_{int(freq / 1e3)}kHz_Tfall_wafermap',
            unit="μs"
        )

        # 第二次：保存到 by_subdie/subdieX 文件夹
        plot_wafermap(
            data_matrix=data_list_in_us,
            base_dir=os.path.join(save_path, f'MZI{subdie}'),
            wafer_idx=wafer_idx,
            cbar_label="Tfall (μs)",
            title_prefix=f"Tfall(μs) at {freq / 1e3:.0f}kHz MZI {subdie}",
            value_format=".1f",
            cmap='Blues',
            vmin=10,
            vmax=90,
            save_name=f'wafer{wafer_idx}_MZI{subdie}_{int(freq / 1e3)}kHz_Tfall_wafermap',
            unit="μs"
        )

    print("所有 wafermap 已生成！")

if __name__ == '__main__':
    main()
