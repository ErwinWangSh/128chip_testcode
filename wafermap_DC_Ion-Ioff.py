import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os


def plot_picture_wafermap(picture_path, base_dir, wafer_idx, title_prefix="", save_name=""):
    """
    参数:
        picture_path: 图像文件夹
        base_dir (str): 结果保存目录
        wafer_idx (int/str): 晶圆编号
        title_prefix (str): 图标题前缀
        save_name (str): 保存文件名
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
    if len(picture_path) != 26:
        raise ValueError("数据长度必须为26（对应26个Die）")

    # 创建图形
    fig, ax = plt.subplots(figsize=(12, 12), dpi=500)  # 提高尺寸和分辨率

    # 添加晶圆圆形边界
    wafer_radius = 3.351  # 恢复原始半径
    wafer_circle = plt.Circle((2, 2.5), wafer_radius, color='black', fill=True, linewidth=3, alpha=0.1)
    ax.add_patch(wafer_circle)

    # 添加网格线
    for i in range(7):
        plt.axhline(i - 0.5, color='gray', linestyle='-', linewidth=0.5, zorder=3)
    for j in range(6):
        plt.axvline(j - 0.5, color='gray', linestyle='-', linewidth=0.5, zorder=3)

    # 限制网格线在圆形区域内（可选）
    wafer_circle_for_clip = plt.Circle((2, 2.5), wafer_radius, transform=ax.transData)
    for line in ax.get_lines():
        if line.get_zorder() == 3:
            line.set_clip_path(wafer_circle_for_clip)

    # 设置坐标轴范围（恢复默认）
    ax.set_xlim(-1.352, 5.352)
    ax.set_ylim(5.852, -0.852)
    ax.set_aspect('equal')
    ax.axis('off')

    # 插入图像
    # 插入图像（清晰、适配格子）
    for idx, (row, col) in enumerate(die_positions):
        if idx < len(picture_path):
            image_path = picture_path[idx]
            if image_path and os.path.exists(image_path):
                die_image = plt.imread(image_path)
                inset_ax = ax.inset_axes(
                    [col - 0.49, row - 0.49, 0.98, 0.98],
                    transform=ax.transData
                )
                inset_ax.imshow(die_image, aspect='auto')  # 自动填充区域
                inset_ax.axis('off')

    # 设置标题
    plt.title(f"{title_prefix}\nWafer {wafer_idx}", fontsize=16, pad=20)

    # 紧凑排版
    plt.tight_layout()
    # 保存图像
    save_path = os.path.join(base_dir, f'{save_name}.png')
    plt.savefig(save_path)
    plt.close()
    print(f"Saved wafermap to {save_path}")


if __name__ == '__main__':
    # 基础路径：包含多个CH文件夹
    base_image_dir = "D:/128chip/wafer1_CH_Ion_Ioff_Ion-Ioff"  # 图片根目录
    base_output_dir = "D:/128chip/wafer1_CH_Ion_Ioff_Ion-Ioff/wafer1_CH_Ion_Ioff_Ion-Ioff_wafermap"  # 输出目录
    wafer_idx = 1  # 晶圆编号

    # 创建输出目录（如果不存在）
    os.makedirs(base_output_dir, exist_ok=True)

    # 获取所有 CH 开头的子文件夹
    ch_folders = [f for f in os.listdir(base_image_dir)
                  if os.path.isdir(os.path.join(base_image_dir, f)) and f.startswith("CH")]

    if not ch_folders:
        print("没有找到以 CH 开头的子文件夹")
        exit()

    # 遍历每个 CH 文件夹
    for ch_folder in ch_folders:
        image_folder = os.path.join(base_image_dir, ch_folder)  # 当前CH文件夹路径
        dir_name = ch_folder  # 使用文件夹名作为标题和文件名的一部分

        # 获取该文件夹下所有图片
        image_files = [f for f in os.listdir(image_folder) if f.endswith(('.png', '.jpg', '.jpeg'))]

        if not image_files:
            print(f"{image_folder} 中无图像文件，跳过...")
            continue

        # 按器件名称分组
        devices = {}
        for img_file in image_files:
            # 去掉扩展名后再分割
            filename = os.path.splitext(img_file)[0]
            parts = filename.split('_')  # 如 ["die1", "DC", "Ioff"]

            if len(parts) < 2:
                print(f"跳过文件 {img_file}: 文件名不符合格式")
                continue

            die_part = parts[0]  # 如 "die1"

            # 判断是否以 "die" 开头并包含数字
            if not die_part.startswith('die') or not die_part[3:].isdigit():
                print(f"跳过文件 {img_file}: 无法解析 Die 编号")
                continue

            die_num = int(die_part[3:])  # 提取数字部分，如 1

            if not (1 <= die_num <= 26):
                print(f"跳过文件 {img_file}: Die 编号超出范围 (1-26)")
                continue

            device_name = parts[1]  # 器件名称，如 "DC"

            if device_name not in devices:
                devices[device_name] = [None] * 26

            devices[device_name][die_num - 1] = os.path.join(image_folder, img_file)

        # 为每个器件生成wafermap
        for device_name, image_paths in devices.items():
            plot_picture_wafermap(
                picture_path=image_paths,
                base_dir=base_output_dir,  # 所有图像都保存到同一目录下
                wafer_idx=wafer_idx,
                title_prefix=f"{dir_name}_{device_name}",
                save_name=f"{dir_name}_wafer{wafer_idx}_wafermap_{device_name}"
            )
