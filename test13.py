import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os

from test_1_0620 import read_csv_to_numpy,plot_wafermap

if __name__ == '__main__':
    dc_results = {}
    wafer_idx = 2

    base_dir = f'./Plot_test_13_wafer_{wafer_idx}'
    die_index=[]
    dc_index=[]
    # 目标值
    target_wavelength = 1550

    missing_files = []
    save_path = f'./{base_dir}/die_{die_index}'
    os.makedirs(save_path, exist_ok=True)

    for die_index in range(1,27):
        for dc_index in range(1,34):
            if wafer_idx == 1:
                input_file_path = f'./wafer_test_data/wafer_{wafer_idx}_test_13/IY0KDBG2/Test13_DCSplittingRatio0/{die_index}-{dc_index}.csv'
            else:
                input_file_path = f'./wafer_test_data/wafer_{wafer_idx}_test_13/IZ0KIQG/Test13_DCSplittingRatio0/{die_index}-{dc_index}.csv'
            save_path = f'./{base_dir}/die_{die_index}'
            os.makedirs(save_path, exist_ok=True)

            if not os.path.exists(input_file_path):
                missing_files.append(f'{die_index}-{dc_index}')
                continue  # Skip to next iteration

            columns = ['Pin(dBm)','WL(nm)','Pout1(dBm)','Pout2(dBm)','Ratio']

            data = read_csv_to_numpy(input_file_path, columns)
            # 找到第二列等于1550的行
            mask = data[:, 1] == 1550
            # 获取这些行的第四列的值
            result = 1-data[mask, 4]

            #将结果添加到对应的dc_index键
            if dc_index not in dc_results:
                dc_results[dc_index] = []
            dc_results[dc_index].extend(result)
            # print(dc_results)
        # print(f'{die_index}-{dc_index}:{result}')
        # print(data)
# print(missing_files)

# for dc_index, results in dc_results.items():
#     print(f'dc_index {dc_index}: {results}')
#     print(len(results))
for dc_index,results in dc_results.items():
    if dc_index==1:
        plot_wafermap(
        data_matrix=results,
        base_dir=base_dir,
        wafer_idx=wafer_idx,
        cbar_label="Ratio",
        title_prefix=f"dc{dc_index} Ratio",
        value_format=".3f",
        cmap='Blues',save_name=f'wafermap_dc_{dc_index}.png',
        ),
    else:
        plot_wafermap(
            data_matrix=results,
            base_dir=base_dir,
            wafer_idx=wafer_idx,
            cbar_label="Ratio",
            title_prefix=f"dc{dc_index} Ratio",
            value_format=".3f",
            cmap='Blues', save_name=f'wafermap_dc_{dc_index}.png',
            vmax=1,vmin=0.97
        )
    # plot_wafermap(
    #     data_matrix=results,
    #     base_dir=base_dir,
    #     wafer_idx=wafer_idx,
    #     cbar_label="Ratio",
    #     title_prefix=f"dc{dc_index} Ratio",
    #     value_format=".3f",
    #     cmap='Blues', save_name=f'wafermap_dc_{dc_index}.png',
    #     vmax=1,vmin=0.97
    # )
