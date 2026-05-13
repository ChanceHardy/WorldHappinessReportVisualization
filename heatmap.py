import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt # 通常与 seaborn 一起导入，用于自定义或显示图像
import os # 用于文件路径检查

# --- 1. 读取数据 ---
FILE_PATH = "WHR2023.csv" # 确保这个 CSV 文件在你的脚本运行的相同目录下
try:
    df = pd.read_csv(FILE_PATH)
    print(f"成功从 '{FILE_PATH}' 读取数据。")
except FileNotFoundError:
    print(f"错误: 文件 '{FILE_PATH}' 未找到。")
    print(f"当前工作目录是: {os.getcwd()}")
    print("请确保 CSV 文件与脚本在同一目录，或者提供正确的相对/绝对路径。")
    exit()

# --- 2. 数据预处理 (与之前的 Choropleth 图类似，但这里我们只关注相关列) ---
# 处理缺失值：对于相关性分析，通常需要完整的数值数据。
# df.dropna() 会删除任何包含至少一个缺失值的行。
# 如果你只想针对特定列的缺失值进行处理，可以调整。
original_rows = len(df)
# 我们只关注用于相关性分析的列，所以在这些列上检查并删除NA值
columns_for_correlation = [
    'Ladder score',
    'Explained by: Log GDP per capita',
    'Explained by: Social support',
    'Explained by: Healthy life expectancy',
    'Explained by: Freedom to make life choices',
    'Explained by: Generosity',
    'Explained by: Perceptions of corruption'
]
df_cleaned = df.dropna(subset=columns_for_correlation)
print(f"\n处理缺失值：原始行数 {original_rows}，在相关列上删除含NA值后剩余行数 {len(df_cleaned)}。")

if df_cleaned.empty:
    print("错误：清理数据后，DataFrame 为空，无法进行相关性分析。")
    exit()

# --- 3. 选择用于相关性分析的列 ---
# 正如你的图片中所示:
df_explained = df_cleaned.loc[:, columns_for_correlation]
# 或者直接 df_explained = df_cleaned[columns_for_correlation] 效果相同

# --- 4. 计算相关性矩阵 ---
corr_matrix = df_explained.corr()
print("\n相关性矩阵计算完毕。")

# --- 5. 创建热力图 ---
print("正在创建热力图...")
plt.figure(figsize=(10, 8)) # 设置图像大小，使其更易读

# sns.heatmap() 是核心绘图函数
# corr_matrix: 要绘制的相关性矩阵
# annot=True: 在每个单元格中显示数值
# cmap="Blues": 使用蓝色系的颜色映射方案
# fmt=".2f": 将显示的数值格式化为两位小数
# linewidths=.5: (可选) 在单元格之间添加细线
# cbar=True: (默认) 显示颜色条
sns.heatmap(corr_matrix, annot=True, cmap="Blues", fmt=".2f", linewidths=.5)

plt.title('Correlation Matrix of Happiness Score and Explanatory Factors', fontsize=15) # 添加标题
plt.xticks(rotation=45, ha='right') # (可选) 旋转X轴标签，防止重叠
plt.yticks(rotation=0) # (可选) 确保Y轴标签水平
plt.tight_layout() # (可选) 调整布局以适应所有元素

# --- 6. 显示图像 ---
# 在 .py 脚本中，你需要 plt.show() 来显示图像。
# 在 Jupyter Notebook 中，图像通常会自动显示，但 plt.show() 也是安全的。
print("尝试显示热力图...")
try:
    plt.show()
    print("热力图已显示。")
except Exception as e:
    print(f"显示热力图时发生错误: {e}")
    print("请确保 Matplotlib 和 Seaborn 已正确安装，并且你的环境支持图形显示。")

print("\n脚本执行完毕。")