import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from itertools import islice
from scipy.stats import linregress
import os

from test_1_0620 import read_csv_to_numpy, plot_wafermap

if __name__ == '__main__':

    wafer_idx = 2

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
    if wafer_idx == 1:
        input_file_path = f'./wafer_test_data/wafer_{wafer_idx}_test_89/IY0KDBG/Test8_PDResponsivity0/{die_index}-{pd_index}.csv'
    else:
        input_file_path = f'./wafer_test_data/wafer_{wafer_idx}_test_89/IZ0KIQG/Test8_PDResponsivity0/{die_index}-{pd_index}.csv'