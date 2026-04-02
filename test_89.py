import os
from itertools import islice
import numpy as np
def get_Measure_Power_all(input_file_path):
    """
    读取指定文件中的 Measure Power 总数据
    """
    data_list = []
    measure_power = []
    die_subdie_index = []
    with open(input_file_path, 'r') as file:
        # 跳过前41行，从第42行开始读取
        for line in islice(file, 41, None):
            # 处理每一行数据
            print(line.strip())  # 示例操作：打印每一行内容
            data_list.append(line.strip())
    # 将数据转换为 NumPy 数组
    data_array = np.array([line.split(',') for line in data_list])

    # 提取die 和 subdie 的索引
    die_subdie_index = data_array[:, 4:6]  # 第一列是 die 和 subdie 的索引
    # 提取 Measure Power 列
    measure_power = data_array[:, 10]
    
    return die_subdie_index, measure_power

def get_Measure_Power_device(die_index, subdie_index, measure_power):
    """
    获取指定 die 和 subdie 的 Measure Power
    :param die_index: Die 的索引（1-26）
    :param subdie_index: Subdie 的索引（1-n） n:单个die上的器件个数
    :param measure_power: 所有 Measure Power 数据
    :return: 指定 die 和 subdie 的 Measure Power
    
    die : subdie
    1   :   1       2
    2   :   3       4
    3   :   5       6
    """
    measure_power_die = measure_power[2*die_index-1:2*die_index+1] 
    print(measure_power_die)
    if subdie_index == 1:
        measure_power_subdie = measure_power_die[0]
    elif subdie_index == 2:
        measure_power_subdie = measure_power_die[1]
    return measure_power_subdie


if __name__ == '__main__':

    wafer_idx = 2
    base_dir = f'./test_89_plot'

    missing_files = []

    save_path = f'./{base_dir}/Plot_test_89_wafer_{wafer_idx}'
    os.makedirs(save_path, exist_ok=True)

    if wafer_idx == 1:
        get_Measure_Power_file = f'./wafer_test_data/wafer_{wafer_idx}_test_8/IY0KDBG.csv'
    else:
        get_Measure_Power_file = f'./wafer_test_data/wafer_{wafer_idx}_test_8/IZ0KIQG.csv'

    die_subdie_index, measure_power = get_Measure_Power_all(get_Measure_Power_file)

    # 测试插损提取
    die_index = 26
    subdie_index = 2
    measure_power_device = get_Measure_Power_device(die_index, subdie_index, measure_power)
    print(f'Die {die_index}, Subdie {subdie_index} Measure Power: {measure_power_device}')

    # if wafer_idx == 1:
    #     input_file_path = f'./wafer_test_data/wafer_{wafer_idx}_test_89/IY0KDBG/Test13_DCSplittingRatio0/{die_index}-{dc_index}.csv'
    # else:
    #     input_file_path = f'./wafer_test_data/wafer_{wafer_idx}_test_89/IZ0KIQG/Test13_DCSplittingRatio0/{die_index}-{dc_index}.csv'
