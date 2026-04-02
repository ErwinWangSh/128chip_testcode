import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os

def read_csv_to_numpy(file_path, columns):
    """
    读取CSV文件，将指定列转换为NumPy数组。
    
    参数:
        file_path (str): CSV文件路径。
        columns (list): 需要读取的列名列表。
        
    返回:
        numpy.ndarray: 包含所需列数据的NumPy数组。
    """
    # 使用pandas读取CSV文件
    df = pd.read_csv(file_path)
    
    # 提取指定列并转换为NumPy数组
    numpy_array = df[columns].to_numpy()
    
    return numpy_array

def get_ch_data(data):
    """
    获取通道数据。
    
    返回:
        dict: 包含通道数据的字典。
        dict = {
        'CH0_R': numpy.ndarray,
        'CH0_L': numpy.ndarray,
        'CH1_R': numpy.ndarray,
        ...
        'CH7_R': numpy.ndarray,
        'CH7_L': numpy.ndarray
        }
    """
    # 这里可以添加获取通道数据的逻辑
    CH_data = dict()
    for i in range(8):
        CH_R = data[i, :]
        CH_L = data[i+1, :]

        CH_data[f'CH{i}_R_off'] = CH_R[0:4]
        CH_data[f'CH{i}_L_off'] = CH_L[0:4]
        CH_data[f'CH{i}_R_on'] = CH_R[5:]
        CH_data[f'CH{i}_L_on'] = CH_L[5:]

        CH_data[f'CH{i}_R_off_mean'] = np.mean(CH_data[f'CH{i}_R_off'])
        CH_data[f'CH{i}_R_off_std'] = np.std(CH_data[f'CH{i}_R_off'])
        CH_data[f'CH{i}_R_on_mean'] = np.mean(CH_data[f'CH{i}_R_on'])
        CH_data[f'CH{i}_R_on_std'] = np.std(CH_data[f'CH{i}_R_on'])
        CH_data[f'CH{i}_L_off_mean'] = np.mean(CH_data[f'CH{i}_L_off'])
        CH_data[f'CH{i}_L_off_std'] = np.std(CH_data[f'CH{i}_L_off'])
        CH_data[f'CH{i}_L_on_mean'] = np.mean(CH_data[f'CH{i}_L_on'])
        CH_data[f'CH{i}_L_on_std'] = np.std(CH_data[f'CH{i}_L_on'])

    return CH_data

def get_on_off_currents(ch_dict):
    """
    获取开态和关态电流数据,提取开关态比值
    
    """
    on_data = []
    off_data = []
    ratios = []

    for i in range(8):
        on_data.append(ch_dict[f'CH{i}_R_on'])
        on_data.append(ch_dict[f'CH{i}_L_on'])
        off_data.append(ch_dict[f'CH{i}_R_off'])
        off_data.append(ch_dict[f'CH{i}_L_off'])

        # 计算左右比值
        mean_r_on = ch_dict[f'CH{i}_R_on_mean']
        mean_l_on = ch_dict[f'CH{i}_L_on_mean']
        ratio = mean_r_on / mean_l_on if mean_l_on != 0 else float('inf')
        ratios.append(ratio)

    return on_data, off_data, ratios
def plot_boxplot(on_data, off_data, save_path=None):
    """
    绘制箱线图
    """
    plt.figure(figsize=(14, 6))

    # 子图1：开态电流箱线图
    plt.subplot(1, 2, 1)
    plt.boxplot(on_data, labels=[f'CH{i//2}_{"R" if i%2 == 0 else "L"}_on' for i in range(len(on_data))],
                patch_artist=True, boxprops=dict(facecolor='skyblue', color='black'), 
                whiskerprops=dict(color='black'), flierprops=dict(markerfacecolor='red', marker='o'))
    plt.xticks(rotation=45, ha='right', fontsize=12)
    plt.title("On-State Current Boxplot", fontsize=14)
    plt.ylabel("Current (A)", fontsize=12)

    # 子图2：关态电流箱线图
    plt.subplot(1, 2, 2)
    plt.boxplot(off_data, labels=[f'CH{i//2}_{"R" if i%2 == 0 else "L"}_off' for i in range(len(off_data))],
                patch_artist=True, boxprops=dict(facecolor='lightcoral', color='black'), 
                whiskerprops=dict(color='black'), flierprops=dict(markerfacecolor='red', marker='o'))
    plt.xticks(rotation=45, ha='right', fontsize=12)
    plt.title("Off-State Current Boxplot", fontsize=14)
    plt.ylabel("Current (A)", fontsize=12)

    plt.tight_layout()

    if save_path:
        print(f'Saving boxplot to {save_path}')
        plt.savefig(f'{save_path}/boxplot.png')
    else:
        plt.show()

def plot_bar(ch_dict, ratios, save_path=None):
    """
    绘制左右通道开态平均值的柱状图，并在两柱之间添加比值标签
    """
    # 提取左右通道的 on-state 平均值
    right_means = [ch_dict[f'CH{i}_R_on_mean'] for i in range(8)]
    left_means = [ch_dict[f'CH{i}_L_on_mean'] for i in range(8)]

    # 计算比值（右 / 左）
    ratios = [right_means[i] / left_means[i] if left_means[i] != 0 else float('inf') for i in range(8)]

    x_indexes = np.arange(8)
    bar_width = 0.35

    plt.figure(figsize=(12, 6))

    # 绘制柱状图
    bars_right = plt.bar(x_indexes - bar_width/2, right_means, width=bar_width, label='Right Channel', color='royalblue')
    bars_left = plt.bar(x_indexes + bar_width/2, left_means, width=bar_width, label='Left Channel', color='orange')

    # 添加比值标签在两柱之间上方
    for idx, ratio in enumerate(ratios):
        mid_x = (bars_right[idx].get_x() + bars_left[idx].get_x() + bars_left[idx].get_width()) / 2
        max_height = max(bars_right[idx].get_height(), bars_left[idx].get_height())
        plt.text(mid_x, max_height * 1.05, f'{ratio:.2f}', ha='center', va='bottom', fontsize=12)

    # 设置图表样式
    plt.xticks(x_indexes, [f'CH{i}' for i in range(8)], fontsize=12)
    plt.xlabel("Channel", fontsize=14)
    plt.ylabel("On-State Current Mean (A)", fontsize=12)
    plt.title("Comparison of Left and Right On-State Current Means", fontsize=16)
    plt.legend(fontsize=12)
    plt.ylim(0, max(np.max(right_means), np.max(left_means))*1.3)

    plt.tight_layout()
    if save_path:
        print(f'Saving figure to {save_path}')
        plt.savefig(f'{save_path}/barplot.png')
    else:
        plt.show()


def plot_wafermap_ratios(all_ratios, base_dir):
    """
    绘制统一colorbar范围的wafermap，使用更好的配色方案

    参数:
        all_ratios (list): 包含26个die的ratio值列表的列表
                          (形状为26x8，每个die有8个通道的ratio)
        base_dir (str): 结果保存的基础目录
    """
    # 创建5x6的网格，去掉四个角
    wafer_shape = (6, 5)  # 6行5列
    valid_positions = [
        (0, 1), (0, 2), (0, 3),
        (1, 0), (1, 1), (1, 2), (1, 3), (1, 4),
        (2, 0), (2, 1), (2, 2), (2, 3), (2, 4),
        (3, 0), (3, 1), (3, 2), (3, 3), (3, 4),
        (4, 0), (4, 1), (4, 2), (4, 3), (4, 4),
        (5, 1), (5, 2), (5, 3)
    ]

    # Z字型顺序映射
    z_order = [
        1, 2, 3,
        8, 7, 6, 5, 4,
        9, 10, 11, 12, 13,
        18, 17, 16, 15, 14,
        19, 20, 21, 22, 23,
        26, 25, 24
    ]

    # 计算全局最小最大值 (排除inf和nan)
    all_values = np.array(all_ratios).flatten()
    all_values = all_values[np.isfinite(all_values)]
    vmin = np.percentile(all_values, 5)  # 使用5%分位数作为最小值
    vmax = np.percentile(all_values, 95)  # 使用95%分位数作为最大值

    #调整颜色
    cmap = plt.get_cmap('coolwarm')

    # 为每个通道创建wafermap
    for ch in range(8):
        # 创建空矩阵
        wafermap = np.zeros(wafer_shape)
        wafermap[:] = np.nan  # 将无效位置设为nan

        # 填充数据
        for die_idx in range(26):
            row, col = valid_positions[die_idx]
            wafermap[row, col] = all_ratios[z_order[die_idx] - 1][ch]

        # 创建图形
        fig, ax = plt.subplots(figsize=(8, 8))

        # 绘制热力图 (使用统一的vmin/vmax)
        im = plt.imshow(wafermap, cmap=cmap, vmin=vmin, vmax=vmax)

        # 添加圆形边界（关键新增代码）
        wafer_radius = 3  # 调整这个值控制圆的大小
        wafer_circle = plt.Circle((2, 2.5), wafer_radius, color='black', fill=False, linewidth=3)
        ax.add_patch(wafer_circle)

        # 设置坐标轴范围和比例
        ax.set_xlim(-1, 5)  # 扩大X轴范围
        ax.set_ylim(6.5, -1)  # 扩大Y轴范围（注意反向）
        ax.set_aspect('equal')  # 强制1:1比例

        ax.xaxis.set_visible(True)  # 显示X轴
        ax.yaxis.set_visible(True)  # 显示Y轴

        # 添加colorbar (统一范围)
        cbar = plt.colorbar(im, fraction=0.046, pad=0.04)
        cbar.set_label('Ratio (R/L)', fontsize=12)

        # 标注数值 (自动调整文字颜色)
        for die_idx in range(26):
            row, col = valid_positions[die_idx]
            value = wafermap[row, col]
            if not np.isnan(value):
                plt.text(
                    col, row,
                    f'{value:.2f}',  # 保留2位小数
                    ha='center',
                    va='center',
                    color='black',  # 固定为黑色 ← 关键修改
                    fontsize=16,
                      # 白色半透明背景增强对比
                )

        # 标记无效位置
        invalid_positions = [(0, 0), (0, 4), (5, 0), (5, 4)]
        for pos in invalid_positions:
            plt.gca().add_patch(plt.Rectangle((pos[1] - 0.5, pos[0] - 0.5), 1, 1,
                                              fill=True, color='lightgray', alpha=0.5))

        # 设置标题和坐标
        plt.title(f'Wafermap of CH{ch} Ratio',
                  fontsize=14, pad=20)
        plt.xticks(np.arange(5), np.arange(5) + 1)
        plt.yticks(np.arange(6), np.arange(6) + 1)

        plt.subplots_adjust(left=0.1, right=0.9, top=0.9, bottom=0.1)


        # # 网格线
        # for i in range(7):
        #     plt.axhline(i - 0.5, color='gray', linestyle='-', linewidth=0.5)
        # for j in range(6):
        #     plt.axvline(j - 0.5, color='gray', linestyle='-', linewidth=0.5)

        # 保存图像
        save_path = os.path.join(base_dir, f'wafermap_ch{ch}.png')
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()



if __name__ == '__main__':

    base_dir = './Plot_test_1'
    die_index = 1
    all_ratios = []
    for die_index in range(1, 27):

        input_file_path = f'./wafer_test_data/test_1/IY0KDBG2/Test1_MMIDC0/{die_index}-0.csv'
        save_path = f'./{base_dir}/die_{die_index}'
        os.makedirs(save_path, exist_ok=True)

        columns = ['Ioff1(A)', 'Ioff2(A)', 'Ioff3(A)', 'Ioff4(A)', 'Ioff5(A)',
                'Ion1(A)', 'Ion2(A)', 'Ion3(A)', 'Ion4(A)', 'Ion5(A)']

        data = read_csv_to_numpy(input_file_path, columns)

        ch_dict = get_ch_data(data)

        # # 打印通道数据字典的键
        #print("通道数据字典的键:")
        # for key in ch_dict.keys():
        #     print(key)
        on_data, off_data, ratios = get_on_off_currents(ch_dict)
        all_ratios.append(ratios)
        # plot_boxplot(on_data, off_data, save_path)
        # print(f'die{die_index}: {ratios}')
        # plot_bar(ch_dict, ratios, save_path)
    # print(all_ratios)
    plot_wafermap_ratios(all_ratios, base_dir)

# 新增的wafermap绘图调用

