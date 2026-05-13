import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import os

# --- 0. 模拟数据 (或加载你的 happy_df) ---
FILE_PATH = "WHR2023.csv"
try:
    df_raw = pd.read_csv(FILE_PATH)
    print(f"成功从 '{FILE_PATH}' 读取数据。")
    happy_df = df_raw.copy()
    columns_for_distplot_simplified = [
        'Score', 'GDP per capita', 'Social support', 'Life expectancy',
        'Freedom', 'Generosity', 'Perceptions of corruption'
    ]
    original_column_names = {
        'Ladder score': 'Score',
        'Logged GDP per capita': 'GDP per capita',
        'Social support': 'Social support',
        'Healthy life expectancy': 'Life expectancy',
        'Freedom to make life choices': 'Freedom',
        'Generosity': 'Generosity',
        'Perceptions of corruption': 'Perceptions of corruption'
    }
    happy_df_selected_original = happy_df[[col for col in original_column_names.keys() if col in happy_df.columns]].copy()
    happy_df_renamed = happy_df_selected_original.rename(columns=original_column_names)
    # 在重命名后，只选取 columns_for_distplot_simplified 中实际存在的列
    final_cols_to_use = [col for col in columns_for_distplot_simplified if col in happy_df_renamed.columns]
    happy_df = happy_df_renamed[final_cols_to_use].dropna()

except FileNotFoundError:
    print(f"错误: 文件 '{FILE_PATH}' 未找到。")
    exit()
except KeyError as e:
    print(f"错误: 列名映射或选择时发生 KeyError: {e}")
    exit()
if happy_df.empty:
    print("错误：处理数据后，happy_df 为空。")
    exit()

# --- 1. 定义要绘制分布图的列 ---
columns_to_plot = final_cols_to_use # 使用实际存在的列

# --- 2. 创建图形和子图布局 ---
num_columns_to_plot = len(columns_to_plot)
n_subplot_cols = 2
n_subplot_rows = (num_columns_to_plot + n_subplot_cols - 1) // n_subplot_cols

plt.figure(figsize=(16, 4 * n_subplot_rows)) # 调整了 figsize，宽度稍减，高度根据行数
print(f"\n为 {num_columns_to_plot} 个选定特征创建分布图，布局为 {n_subplot_rows} 行 x {n_subplot_cols} 列...")

# --- 3. 循环遍历选定的列并绘制 distplot ---
for i, column_name in enumerate(columns_to_plot):
    ax = plt.subplot(n_subplot_rows, n_subplot_cols, i + 1)
    try:
        # 调整直方图的透明度和KDE线的宽度，使KDE线更突出
        sns.distplot(happy_df[column_name], color='red',
                     hist_kws={'alpha': 0.4},  # 设置直方图透明度
                     kde_kws={'linewidth': 2}) # 设置KDE线宽
    except AttributeError: # 回退到 histplot
        sns.histplot(happy_df[column_name], kde=True, color='red',
                     line_kws={'linewidth': 2}, alpha=0.4, stat="density")

    ax.set_title(column_name, fontsize=14, pad=10) # 增加标题和上方元素的间距 (pad)
    ax.set_xlabel(column_name, fontsize=10)
    ax.set_ylabel('Density', fontsize=10)
    ax.tick_params(axis='both', which='major', labelsize=9)


# --- 4. 调整整体布局并显示图像 ---
# 添加一个总标题 (可选)
# fig = plt.gcf() # 获取当前图形
# fig.suptitle("Distribution of Happiness Factors", fontsize=18, y=1.02) # y调整总标题位置

# 使用 tight_layout 调整
# rect 参数可以为总标题留出空间 (如果使用了 suptitle)
# h_pad 和 w_pad 增加子图之间的垂直和水平填充
plt.tight_layout(pad=2.0, h_pad=3.0, w_pad=2.0) # 增加 h_pad 来拉开垂直距离
# 如果有总标题，可能需要类似: plt.tight_layout(rect=[0, 0, 1, 0.96], pad=2.0, h_pad=3.0)

print("尝试显示分布图...")
try:
    plt.show()
    print("分布图已显示。")
except Exception as e:
    print(f"显示分布图时发生错误: {e}")
print("\n脚本执行完毕。")