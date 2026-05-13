import pandas as pd
import matplotlib.pyplot as plt
import os

# --- 0. 模拟数据 (或加载你的 happy_df) ---
FILE_PATH = "WHR2023.csv"
try:
    df_raw = pd.read_csv(FILE_PATH)
    print(f"成功从 '{FILE_PATH}' 读取数据。")

    cols_for_pairplot_original = [
        'Ladder score', 'Logged GDP per capita', 'Social support',
        'Freedom to make life choices', 'Generosity', 'Perceptions of corruption'
    ]
    happy_df = df_raw.copy()
    happy_df = happy_df[cols_for_pairplot_original].dropna()

    rename_dict_for_plot = {
        'Ladder score': 'Score',
        'Logged GDP per capita': 'GDP per capita',
        'Social support': 'Social support',
        'Freedom to make life choices': 'Freedom',
        'Generosity': 'Generosity', # 保持不变，如果列名已经是这个
        'Perceptions of corruption': 'Perceptions of corruption' # 保持不变
    }
    happy_df = happy_df.rename(columns=rename_dict_for_plot)

except FileNotFoundError:
    print(f"错误: 文件 '{FILE_PATH}' 未找到。")
    print(f"当前工作目录是: {os.getcwd()}")
    exit()
except KeyError as e:
    print(f"错误: 列名映射或选择时发生 KeyError: {e}")
    exit()

if happy_df.empty:
    print("错误：处理数据后，happy_df 为空，无法创建配对图。")
    exit()

# --- 1. 定义要绘制的列 ---
selected_columns = ['Score', 'GDP per capita', 'Social support', 'Freedom', 'Generosity', 'Perceptions of corruption']

missing_cols = [col for col in selected_columns if col not in happy_df.columns]
if missing_cols:
    print(f"错误: 以下选定列在 happy_df 中不存在: {missing_cols}")
    exit()

# --- 2. 创建子图网格 ---
n_cols = len(selected_columns)
# 尝试一个稍大一点的 figsize，但关键在于后续的调整
fig, axes = plt.subplots(nrows=n_cols, ncols=n_cols, figsize=(20, 20)) # 初始 figsize

if n_cols == 1:
    axes = np.array([[axes]]) # 确保是2D数组，需要 import numpy as np
elif axes.ndim == 1: # 如果 selected_columns 数量导致 axes 是一维的
    if n_cols > 0 : # 避免 selected_columns 为空
        if fig.get_axes()[0].get_subplotspec().is_first_col(): # nrows=1
            axes = axes.reshape(1, -1)
        else: # ncols=1
            axes = axes.reshape(-1, 1)


print(f"\n为 {n_cols} 个选定特征创建配对图...")

# --- 3. 循环遍历选定的列以填充子图 ---
for i, column1 in enumerate(selected_columns):
    for j, column2 in enumerate(selected_columns):
        ax = axes[i, j]

        if i == j:
            # 对角线元素: 直方图
            ax.hist(happy_df[column1], bins=15, color='skyblue', edgecolor='black') # 减少 bins 数量
            # 将标题放在直方图内部或上方，并减小字体
            ax.set_title(f'{column1}', fontsize=10, y=1.0, pad=-14) # y 和 pad 调整标题位置
            ax.tick_params(axis='both', which='major', labelsize=8) # 调整刻度标签大小
            if j == 0: # 只为第一列的直方图添加Y轴标签
                 ax.set_ylabel('Frequency', fontsize=9)
            else:
                ax.set_yticklabels([])


        else:
            # 非对角线元素: 散点图
            ax.scatter(happy_df[column2], happy_df[column1], color='coral', alpha=0.4, s=15) # 减小 alpha 和 s
            ax.tick_params(axis='both', which='major', labelsize=8) # 调整刻度标签大小

            # 只在最底部和最左边的图表显示轴标签
            if i == n_cols - 1: # 最底行
                ax.set_xlabel(column2, fontsize=9)
            else:
                ax.set_xticklabels([]) # 隐藏非底部的X轴刻度标签

            if j == 0: # 最左列
                ax.set_ylabel(column1, fontsize=9)
            else:
                ax.set_yticklabels([]) # 隐藏非左侧的Y轴刻度标签

        # 移除内部图表的刻度线，以减少混乱
        if j > 0: # 非第一列
            ax.tick_params(axis='y', which='both', left=False, right=False, labelleft=False)
        if i < n_cols - 1: # 非最后一行
            ax.tick_params(axis='x', which='both', bottom=False, top=False, labelbottom=False)


# --- 4. 调整整体布局并显示图像 ---
fig.suptitle('Pair Plot of Selected Happiness Factors', fontsize=22, y=0.99) # 调整 y 使其不与子图太近

# 使用 fig.subplots_adjust 来更精细地控制间距
# left, bottom, right, top 是子图区域相对于图形窗口的边界
# wspace 和 hspace 是子图之间的水平和垂直间距
plt.subplots_adjust(left=0.05, right=0.98, bottom=0.05, top=0.93, wspace=0.1, hspace=0.1)
# 上面的 tight_layout 可能会与 subplots_adjust 冲突，通常只用一个
# plt.tight_layout(rect=[0, 0.03, 1, 0.95]) # rect=[left, bottom, right, top]

print("尝试显示配对图...")
try:
    plt.show()
    print("配对图已显示。")
except Exception as e:
    print(f"显示配对图时发生错误: {e}")

print("\n脚本执行完毕。")