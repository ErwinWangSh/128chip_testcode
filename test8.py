import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from itertools import islice
from scipy.stats import linregress
import os

from test_1_0620 import read_csv_to_numpy, plot_wafermap


def dbm_to_mw(dbm):
    return 10 ** (dbm / 10)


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
            # print(line.strip())  # 示例操作：打印每一行内容
            data_list.append(line.strip())
    # 将数据转换为 NumPy 数组
    # data_array = np.array([line.split(',') for line in data_list])
    data_array = np.array([line.strip().strip(',').split(',') for line in data_list])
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
    measure_power_die = measure_power[2 * die_index - 1:2 * die_index + 1]
    # print(measure_power_die)
    if subdie_index == 1:
        measure_power_subdie = measure_power_die[0]
    elif subdie_index == 2:
        measure_power_subdie = measure_power_die[1]
    return measure_power_subdie


# def extract_column_data_pandas(file_path, k, start_row=43, end_row=94):
#     # 读取CSV文件，注意header=None表示没有标题行
#     df = pd.read_csv(file_path, header=None)
#     # 提取第k列的43-94行(因为pandas也是0-based索引，所以43-94行对应iloc[42:94])
#     extracted_data = df.iloc[42:94, k].astype(float).tolist()
#     return extracted_data
def plot_data_with_slope(x_data, y_data, x_label='X Axis', y_label='Y Axis', title='X-Y Line Plot', save_path=None):
    plt.figure(figsize=(10, 6))  # 设置图形大小

    # 绘制折线图
    plt.plot(x_data, y_data,
             marker='o',  # 数据点标记为圆圈
             linestyle='-',  # 实线连接
             color='b',  # 蓝色线条
             linewidth=2,  # 线宽
             markersize=6)  # 标记大小

    # 使用线性回归进行拟合
    slope, intercept = np.polyfit(x_data, y_data, 1)

    # 创建拟合直线的数据
    fit_line_y = slope * np.array(x_data) + intercept

    # 添加斜率标注文本
    slope_text = f'Fit Slope: {slope:.4f}'
    plt.annotate(slope_text,
                 xy=(0.05, 0.95),  # 文本位置（坐标系左下角为0,0，右上角为1,1）
                 xycoords='axes fraction',
                 fontsize=12,
                 bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

    # 绘制拟合曲线
    plt.plot(x_data, fit_line_y,
             linestyle='--',
             color='red',
             alpha=0.7,
             label=None
             )

    # 添加标签和标题
    plt.xlabel(x_label, fontsize=12)
    plt.ylabel(y_label, fontsize=12)
    plt.title(title, fontsize=14)

    # 添加网格
    plt.grid(True, linestyle='--', alpha=0.6)
    # plt.legend()

    # 自动调整布局
    plt.tight_layout()

    if save_path:
        print(f'Saving responsiveness to {save_path}')
        plt.savefig(f'{save_path}/{die_index}-{pd_index}.png')
    else:
        plt.show()


def plot_slope_boxplots(slope1_list, slope2_list,
                        x_labels=['PD1', 'PD2'],
                        y_label='responsiveness value',
                        title='Comparison of PD responsiveness',y_lim=None):
    """
    绘制两组斜率的箱线图对比

    参数:
        slope1_list (list): 第一组斜率数据
        slope2_list (list): 第二组斜率数据
        x_labels (list): x轴标签，默认['Slope1', 'Slope2']
        y_label (str): y轴标签
        title (str): 图表标题
    """
    plt.figure(figsize=(8, 6))

    # 准备箱线图数据
    data = [slope1_list, slope2_list]
    # 计算统计量
    means = [np.mean(lst) for lst in data]
    variances = [np.var(lst) for lst in data]
    # 绘制箱线图
    box = plt.boxplot(data,
                      patch_artist=True,  # 允许填充颜色
                      labels=x_labels,  # 设置x轴标签
                      widths=0.6)  # 设置箱体宽度

    # 设置箱体颜色
    colors = ['lightblue', 'lightgreen']
    for patch, color in zip(box['boxes'], colors):
        patch.set_facecolor(color)

        # # 添加均值标记（钻石形状）
        # plt.scatter(x=[1, 2], y=means, color='red', marker='D', s=100, label='Mean')

    # 添加统计信息标注
    for i, (mean, var) in enumerate(zip(means, variances)):
        plt.text(i + 1, mean * 1,  # 位置略高于均值
                 f'Mean: {mean:.3f}\nVar: {var:.3f}',
                 ha='center', va='bottom',
                 bbox=dict(facecolor='white', alpha=0.8))

    # 设置y轴范围（如果指定了y_lim）
    if y_lim is not None:
        plt.ylim(*y_lim)  # 解包元组
    # 设置图表元素
    plt.xlabel('PD Type', fontsize=12)
    plt.ylabel(y_label, fontsize=12)
    plt.title(title, fontsize=14)
    plt.grid(axis='y', linestyle='--', alpha=0.6)
    # plt.legend()

    plt.tight_layout()

    save_path = os.path.join(base_dir, f'Comparison of PD responsiveness.png')
    plt.savefig(save_path)
    print(f'Saving responsiveness comparison to {save_path}')


if __name__ == '__main__':

    wafer_idx = 1

    base_dir = f'./Plot_test_8_wafer_{wafer_idx}'
    die_index = []
    pd_index = []
    # 目标值
    target_wavelength = 1550

    missing_files = []
    # save_path = f'./{base_dir}/die_{die_index}'
    # os.makedirs(save_path, exist_ok=True)
    slope1_list = []
    slope2_list = []
    loss1_list=[]
    loss2_list=[]
    for die_index in range(1, 27):

        for pd_index in range(1, 3):
            if wafer_idx == 1:
                input_file_path = f'./wafer_test_data/wafer_{wafer_idx}_test_89/IY0KDBG/Test8_PDResponsivity0/{die_index}-{pd_index}.csv'
            else:
                input_file_path = f'./wafer_test_data/wafer_{wafer_idx}_test_89/IZ0KIQG/Test8_PDResponsivity0/{die_index}-{pd_index}.csv'

            save_path = f'./{base_dir}/PD responsiveness in 1550nm'
            os.makedirs(save_path, exist_ok=True)

            if wafer_idx == 1:
                get_Measure_Power_file = f'./wafer_test_data/wafer_{wafer_idx}_test_89/IY0KDBG.csv'
            else:
                get_Measure_Power_file = f'./wafer_test_data/wafer_{wafer_idx}_test_89/IZ0KIQG.csv'

            die_subdie_index, measure_power = get_Measure_Power_all(get_Measure_Power_file)
            los=get_Measure_Power_device(die_index, pd_index, measure_power)
            loss = (10 - los.astype(float)) / 2
            # loss = get_Measure_Power_device(die_index, pd_index, measure_power)
            # print(loss)

            if not os.path.exists(input_file_path):
                missing_files.append(f'{die_index}-{pd_index}')
                continue  # Skip to next iteration

            columns = ['Pin(dBm)', 'WL(nm)', 'V(V)', 'I(A)']

            data = read_csv_to_numpy(input_file_path, columns)
            # print(data)
            pd_in_db = data[:, 0] - loss
            pd_in_mw = dbm_to_mw(pd_in_db)
            pd_I = -(data[:, 3]) * 1000

            if pd_index == 1:
                 # = (pd_I[-1] - pd_I[0]) / (pd_in_mw[-1] - pd_in_mw[0])  # 修正了分母应该是pd_in_mw
                loss1_list.append(loss)
            else:
                # slope = (pd_I[-1] - pd_I[0]) / (pd_in_mw[-1] - pd_in_mw[0])  # 修正了分母应该是pd_in_mw
                loss2_list.append(loss)

            # 计算斜率部分修改为：
            if pd_index == 1:
                # slope = (pd_I[-1] - pd_I[0]) / (pd_in_mw[-1] - pd_in_mw[0])  # 修正了分母应该是pd_in_mw
                # 使用linregress计算斜率
                result = linregress(pd_in_mw, pd_I)
                slope = result.slope
                slope1_list.append(slope)
            else:
                result = linregress(pd_in_mw, pd_I)
                slope = result.slope                # slope = (pd_I[-1] - pd_I[0]) / (pd_in_mw[-1] - pd_in_mw[0])  # 修正了分母应该是pd_in_mw
                slope2_list.append(slope)

            plot_data_with_slope(pd_in_mw, pd_I, x_label='P(mW)', y_label='I(mA)', title=f'{die_index}-{pd_index} responsiveness',save_path=save_path)
    # print(slope1_list)
    # print(loss1_list)
    # print(len(loss1_list))
    # 循环结束后计算平均值
    # avg_slope1 = sum(slope1_list) / len(slope1_list) if slope1_list else 0
    # avg_slope2 = sum(slope2_list) / len(slope2_list) if slope2_list else 0

    # print(f"PD1的平均斜率: {avg_slope1}")
    # print(f"PD2的平均斜率: {avg_slope2}")

    plot_slope_boxplots(slope1_list, slope2_list,
                        x_labels=['PD1', 'PD2'],
                        y_label='responsiveness value(A/W)',
                        title=f'Comparison of wafer{wafer_idx} PD responsiveness (1550nm, -1.2V)',y_lim=(0.9,1.3))


    # print(pd_in_mw)
    # print(pd_I)
# pd_loss_index=extract_column_data_pandas(file_path=r"D:\128chip\wafer_test_data\wafer_2_test_8\IZ0KIQG.CSV",k=10)
# print(pd_loss_index)
    plot_wafermap(
        data_matrix=slope1_list,
        base_dir=base_dir,
        wafer_idx=wafer_idx,
        cbar_label="responsiveness value",
        title_prefix=f"PD1 Responsiveness value (A/W) \n (1550nm,-1.2V)",
        value_format=".2f",
        cmap='Blues',
        vmin=1,
        vmax=1.3,
        save_name=f'wafermap_PD1_Responsiveness.png'
    )

    plot_wafermap(
        data_matrix=slope2_list,
        base_dir=base_dir,
        wafer_idx=wafer_idx,
        cbar_label="responsiveness value",
        title_prefix=f"PD2 Responsiveness value (A/W)\n (1550nm,-1.2V)",
        value_format=".2f",
        cmap='Blues',
        vmin=1,
        vmax=1.3,
        save_name=f'wafermap_PD2_Responsiveness.png'
    )