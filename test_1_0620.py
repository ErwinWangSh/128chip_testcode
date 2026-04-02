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
        CH_R = data[i * 2, :]
        CH_L = data[i * 2 + 1, :]

        CH_data[f'CH{i}_R_off'] = CH_R[0:5]
        CH_data[f'CH{i}_L_off'] = CH_L[0:5]
        CH_data[f'CH{i}_R_on'] = CH_R[5:]
        CH_data[f'CH{i}_L_on'] = CH_L[5:]

        CH_data[f'CH{i}_R_off_mean'] = np.mean(CH_data[f'CH{i}_R_off'])
        CH_data[f'CH{i}_R_off_mid'] = np.median(CH_data[f'CH{i}_R_off'])
        CH_data[f'CH{i}_R_off_std'] = np.std(CH_data[f'CH{i}_R_off'])

        CH_data[f'CH{i}_R_on_mean'] = np.mean(CH_data[f'CH{i}_R_on'])
        CH_data[f'CH{i}_R_on_mid'] = np.median(CH_data[f'CH{i}_R_on'])
        CH_data[f'CH{i}_R_on_std'] = np.std(CH_data[f'CH{i}_R_on'])

        CH_data[f'CH{i}_L_off_mean'] = np.mean(CH_data[f'CH{i}_L_off'])
        CH_data[f'CH{i}_L_off_mid'] = np.median(CH_data[f'CH{i}_L_off'])
        CH_data[f'CH{i}_L_off_std'] = np.std(CH_data[f'CH{i}_L_off'])

        CH_data[f'CH{i}_L_on_mean'] = np.mean(CH_data[f'CH{i}_L_on'])
        CH_data[f'CH{i}_L_on_mid'] = np.median(CH_data[f'CH{i}_L_on'])
        CH_data[f'CH{i}_L_on_std'] = np.std(CH_data[f'CH{i}_L_on'])

    return CH_data


def get_on_off_currents(ch_dict, mode='mean'):
    """
    获取开态和关态电流数据,提取开关态比值
    mode: mean, median。提取开态和关态的平均值或中位数。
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
        if mode == 'mean':
            r_on = ch_dict[f'CH{i}_R_on_mean']
            l_on = ch_dict[f'CH{i}_L_on_mean']
        elif mode == 'mid':
            r_on = ch_dict[f'CH{i}_R_on_mid']
            l_on = ch_dict[f'CH{i}_L_on_mid']

        ratio = r_on / l_on if l_on != 0 else float('inf')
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
                whiskerprops=dict(color='black'), flierprops=dict(markerfacecolor='red', markersize=2))
    plt.xticks(rotation=45, ha='right', fontsize=12)
    plt.title("On-State Current Boxplot", fontsize=14)
    plt.ylabel("Current (A)", fontsize=12)

    # 子图2：关态电流箱线图
    plt.subplot(1, 2, 2)
    plt.boxplot(off_data, labels=[f'CH{i//2}_{"R" if i%2 == 0 else "L"}_off' for i in range(len(off_data))],
                patch_artist=True, boxprops=dict(facecolor='lightcoral', color='black'),
                whiskerprops=dict(color='black'), flierprops=dict(markerfacecolor='red', marker='o', markersize=2))
    plt.xticks(rotation=45, ha='right', fontsize=12)
    plt.title("Off-State Current Boxplot", fontsize=14)
    plt.ylabel("Current (A)", fontsize=12)

    plt.tight_layout()

    if save_path:
        # print(f'Saving boxplot to {save_path}')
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
    bars_right = plt.bar(x_indexes - bar_width / 2, right_means, width=bar_width, label='Right Channel',
                         color='royalblue')
    bars_left = plt.bar(x_indexes + bar_width / 2, left_means, width=bar_width, label='Left Channel', color='orange')

    # 添加比值标签在两柱之间上方
    for idx, ratio in enumerate(ratios):
        mid_x = (bars_right[idx].get_x() + bars_left[idx].get_x() + bars_left[idx].get_width()) / 2
        max_height = max(bars_right[idx].get_height(), bars_left[idx].get_height())
        plt.text(mid_x, max_height * 1.05, f'{ratio:.2f}', ha='center', va='bottom', fontsize=12)

    # 设置图表样式
    plt.xticks(x_indexes, [f'CH{i}' for i in range(8)], fontsize=12)
    plt.xlabel("Channel", fontsize=14)
    plt.ylabel(f"On-State Current {mode} (A)", fontsize=12)
    plt.title(f"Comparison of Left and Right On-State Current {mode}s", fontsize=16)
    plt.legend(fontsize=12)
    plt.ylim(0, max(np.max(right_means), np.max(left_means)) * 1.3)

    plt.tight_layout()
    if save_path:
        # print(f'Saving figure to {save_path}')
        plt.savefig(f'{save_path}/barplot.png')
    else:
        plt.show()


def plot_wafermap(data_matrix, base_dir, wafer_idx, cbar_label="", title_prefix="",
                  value_format=".3f", cmap='Blues', vmin=None, vmax=None,save_name="",unit=""
                  ):
    """
    参数:
        data_matrix (list/np.array): 二维数据矩阵，形状为 (die_num, value_num)
        base_dir (str): 结果保存目录
        wafer_idx (int/str): 晶圆编号
        cbar_label (str): colorbar标题名字
        title_prefix (str): 图标题前缀
        value_format (str): 数值显示格式
        cmap (str): 颜色映射
        vmin/vmax (float): 颜色/数据范围
    """
    # 固定晶圆布局（5列×6行，去掉四个角）
    die_positions = [
        (0, 1), (0, 2), (0, 3),  # 第一行（3个Die）左到右
        (1, 0), (1, 1), (1, 2), (1, 3), (1, 4),  # 第二行（5个）右到左
        (2, 0), (2, 1), (2, 2), (2, 3), (2, 4),  # 第三行（5个）左到右
        (3, 0), (3, 1), (3, 2), (3, 3), (3, 4),  # 第四行（5个）右到左
        (4, 0), (4, 1), (4, 2), (4, 3), (4, 4),  # 第五行（5个）左到右
        (5, 1), (5, 2), (5, 3)  # 第六行（3个）左到右
    ]

    # 检查数据长度是否匹配
    if len(data_matrix) != 26:
        raise ValueError("数据长度必须为26（对应26个Die）")

    # 创建空晶圆网格
    wafer_shape = (6, 5)  # 6行5列
    wafermap = np.full(wafer_shape, np.nan)

    # 填充数据到晶圆网格
    for idx, (row, col) in enumerate(die_positions):
        if idx < len(data_matrix):
            wafermap[row, col] = data_matrix[idx]

    # 自动确定颜色范围(如果未指定)
    valid_data = np.array(data_matrix)[np.isfinite(data_matrix)]
    if vmin is None:
        vmin = np.percentile(valid_data, 5) if len(valid_data) > 0 else 0
    if vmax is None:
        vmax = np.percentile(valid_data, 95) if len(valid_data) > 0 else 1

    # 创建图形
    fig, ax = plt.subplots(figsize=(8, 8))

    # 绘制热力图
    im = plt.imshow(wafermap, cmap=cmap, vmin=vmin, vmax=vmax, zorder=2)

    # 添加圆形边界（关键新增代码）
    wafer_radius = 3.351  # 调整这个值控制圆的大小
    wafer_circle = plt.Circle((2, 2.5), wafer_radius, color='black', fill=True, linewidth=3, alpha=0.1, zorder=0)
    ax.add_patch(wafer_circle)

    # 添加网格线
    for i in range(7):
        plt.axhline(i - 0.5, color='gray', linestyle='-', linewidth=0.5, zorder=3)
    for j in range(6):
        plt.axvline(j - 0.5, color='gray', linestyle='-', linewidth=0.5, zorder=3)

    # 限制网格线在圆形区域内
    wafer_circle_for_clip = plt.Circle((2, 2.5), wafer_radius, transform=ax.transData)
    for line in ax.get_lines():
        if line.get_zorder() == 3:
            line.set_clip_path(wafer_circle_for_clip)

    # 设置坐标轴
    ax.set_xlim(-1.352, 5.352)
    ax.set_ylim(5.852, -0.852)
    ax.set_aspect('equal')
    ax.axis('off')

    # 添加 colorbar
    cbar = plt.colorbar(im, fraction=0.046, pad=0.04)
    cbar.set_label(cbar_label, fontsize=12)

    # 设置 colorbar 刻度为科学计数法
    import matplotlib.ticker as ticker
    cbar.formatter = ticker.ScalarFormatter(useMathText=True)
    cbar.formatter.set_scientific(True)
    cbar.formatter.set_powerlimits((-2, 3))  # 根据你的数据调整这个范围
    cbar.update_ticks()


    # 标注数值
    for idx, (row, col) in enumerate(die_positions):
        if idx < len(data_matrix) and not np.isnan(wafermap[row, col]):
            plt.text(
                col, row,
                f"{wafermap[row, col]:{value_format}}",
                ha='center',
                va='center',
                color='black',
                fontsize=12
            )

        # 计算有效数据的平均值和标准差
    valid_data = np.array(data_matrix)[np.isfinite(data_matrix)]
    mean_value = np.mean(valid_data)
    std_value = np.std(valid_data)

    # 添加文本到底部中央
    plt.figtext(0.5, 0.05,  # Y坐标从 0.02 改为 0.05，往上移动
                f"Mean: {mean_value:{value_format}}({unit}), Std: {std_value:{value_format}}({unit})",
                ha='center', va='center',
                fontsize=16, color='black')
    # 设置标题
    plt.title(f"{title_prefix}\nWafer {wafer_idx}", fontsize=16, pad=20)

    # 保存图像
    save_path = os.path.join(base_dir, f'{save_name}.png')
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path)
    plt.close()
    print(f"Saved wafermap to {save_path}")

if __name__ == '__main__':

    wafer_idx = 1
    mode = 'mid'  # 'mean' or 'mid' 提取平均值或中位数，用于计算分光比
    base_dir = f'./Plot_test_1_wafer_{wafer_idx}_{mode}'

    die_index = 1
    all_ratios = []

    for die_index in range(1, 27):

        if wafer_idx == 1:
            input_file_path = f'./wafer_test_data/wafer_{wafer_idx}_test_1/IY0KDBG2/Test1_MMIDC0/{die_index}-0.csv'
        else:
            input_file_path = f'./wafer_test_data/wafer_{wafer_idx}_test_1/IZ0KIQG/Test1_MMIDC0/{die_index}-0.csv'

        save_path = f'./{base_dir}/die_{die_index}'
        os.makedirs(save_path, exist_ok=True)

        columns = ['Ioff1(A)', 'Ioff2(A)', 'Ioff3(A)', 'Ioff4(A)', 'Ioff5(A)',
                   'Ion1(A)', 'Ion2(A)', 'Ion3(A)', 'Ion4(A)', 'Ion5(A)']

        data = read_csv_to_numpy(input_file_path, columns)
        # print(data)

        ch_dict = get_ch_data(data)
        # print(ch_dict)
        # # 打印通道数据字典的键
        # print("通道数据字典的键:")
        # for key in ch_dict.keys():
        #     print(key)
        on_data, off_data, ratios = get_on_off_currents(ch_dict, mode=mode)
        all_ratios.append(ratios)

        plot_boxplot(on_data, off_data, save_path)
        plot_bar(ch_dict, ratios, save_path)

    for ch in range(8):
        ch_data = [die_data[ch] for die_data in all_ratios]
        plot_wafermap(
            data_matrix=ch_data,
            base_dir=base_dir,
            wafer_idx=wafer_idx,
            cbar_label="Ratio",
            title_prefix=f"CH{ch} Ratio (R/L)",
            value_format=".2f",
            cmap='Blues',
            vmin=0.5,
            vmax=1.5,
            save_name=f'wafermap_ch{ch}.png'
        )
    print(ch_data)

