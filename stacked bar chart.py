import pandas as pd
import plotly.express as px
import plotly.io as pio # 如果需要设置渲染器
import os
import pycountry_convert as pc # 用于获取大洲信息

# --- 0. 设置 Plotly 渲染器 (可选，根据你的环境调整) ---
# 如果在 VS Code 中运行，可以尝试 "vscode"
# pio.renderers.default = "vscode"
# 如果希望在浏览器中打开
pio.renderers.default = "browser"


# --- 1. 读取数据 ---
FILE_PATH = "WHR2023.csv"
try:
    df = pd.read_csv(FILE_PATH)
    print(f"成功从 '{FILE_PATH}' 读取数据。")
except FileNotFoundError:
    print(f"错误: 文件 '{FILE_PATH}' 未找到。")
    print(f"当前工作目录是: {os.getcwd()}")
    exit()

# --- 2. 数据预处理 ---
# 2.1 处理缺失值
# 对于这个分析，我们需要 "Explained by: ..." 列是数值且没有缺失
# 同时，我们也需要能够确定国家的大洲
columns_to_check_na = [
    'Country name', # 用于获取大洲
    'Explained by: Log GDP per capita',
    'Explained by: Social support',
    'Explained by: Healthy life expectancy',
    'Explained by: Freedom to make life choices',
    'Explained by: Generosity',
    'Explained by: Perceptions of corruption'
]
df_cleaned = df.dropna(subset=columns_to_check_na)
print(f"\n处理缺失值：在关键列上删除含NA值后剩余行数 {len(df_cleaned)}。")

if df_cleaned.empty:
    print("错误：清理数据后，DataFrame 为空，无法进行分析。")
    exit()

# 2.2 标准化国家名称 (与之前 Choropleth 图一致)
country_name_map_initial = {
    'Taiwan Province of China': 'Taiwan',
    'Kosovo': 'Kosovo',
    'Hong Kong S.A.R. of China': 'Hong Kong',
    'Congo (Brazzaville)': 'Congo',
    'Turkiye': 'Turkey',
    'Congo (Kinshasa)': 'Democratic Republic of the Congo'
}
# 创建一个副本进行修改，以避免 SettingWithCopyWarning
df_processed = df_cleaned.copy()
df_processed['Country name'] = df_processed['Country name'].replace(country_name_map_initial)
print("\n国家名称已初步替换。")

# 2.3 添加 'Continent' 列 (使用 pycountry_convert)
def country_to_continent_name(country_name):
    """将国家名称转换为完整的大洲名称"""
    try:
        country_alpha2 = pc.country_name_to_country_alpha2(country_name, cn_name_format="default")
        continent_code = pc.country_alpha2_to_continent_code(country_alpha2)
        continent_name = pc.convert_continent_code_to_continent_name(continent_code)
        return continent_name
    except: # pylint: disable=bare-except
        # 特殊情况处理
        if country_name == "Kosovo":
            return 'Europe'
        # 你可以在这里添加更多特殊情况，例如：
        # if country_name == "Congo": # 'Congo' 之前被简化了
        #     return 'Africa'
        # if country_name == "Democratic Republic of the Congo":
        #     return 'Africa'
        return "Unknown" # 或者 None，然后过滤掉

df_processed['Continent'] = df_processed['Country name'].apply(country_to_continent_name)

# 手动修正 (如果需要，基于 'Unknown' 的检查)
# 例子：
df_processed.loc[df_processed['Country name'] == 'Congo', 'Continent'] = 'Africa'
df_processed.loc[df_processed['Country name'] == 'Democratic Republic of the Congo', 'Continent'] = 'Africa'


# 过滤掉无法确定大洲的国家，因为它们无法参与按大洲的分组聚合
df_processed = df_processed[df_processed['Continent'] != "Unknown"]
df_processed = df_processed.dropna(subset=['Continent']) # 确保 Continent 列没有 NaN

if df_processed.empty:
    print("错误：添加大洲信息并过滤后，DataFrame 为空。")
    exit()

print("\n大洲信息已添加并处理。")

# --- 3. 计算每个大洲的特征平均值 ---
# 选择我们想要聚合的 "Explained by: ..." 列
characteristic_cols = [
    'Explained by: Log GDP per capita',
    'Explained by: Social support',
    'Explained by: Healthy life expectancy',
    'Explained by: Freedom to make life choices',
    'Explained by: Generosity',
    'Explained by: Perceptions of corruption'
]

# 按 'Continent' 分组并计算这些特征列的平均值
continent_characteristic_mean = df_processed.groupby('Continent')[characteristic_cols].mean()
print("\n已计算各大洲特征平均值:")
print(continent_characteristic_mean)

# --- 4. 转换数据为长格式 (Melt) 以便绘图 ---
# .reset_index() 将 'Continent' 从索引变回普通列
# .melt() 将宽格式数据转换为长格式
# id_vars: 保持不变的列 (标识符变量)
# var_name: 新的包含原始列名（特征）的列的名称
# value_name: 新的包含原始值的列的名称
df_melted = continent_characteristic_mean.reset_index().melt(
    id_vars=['Continent'],
    var_name='Characteristic', # 这将成为图例和颜色编码的依据
    value_name='Value'         # 这将是条形的长度
)
print("\n数据已转换为长格式 (melted):")
print(df_melted.head())

# --- 5. 创建堆叠条形图 ---
print("\n正在创建堆叠条形图...")
if df_melted.empty:
    print("错误：Melted DataFrame 为空，无法创建图表。")
    exit()

# 自定义颜色序列 (与图片中的颜色对应)
# 顺序应与 characteristic_cols 中的列顺序一致，或者与 df_melted['Characteristic'].unique() 的顺序一致
# 确保颜色数量与特征数量匹配 (这里是6个特征)
# 图片中的颜色顺序大概是：深蓝、中灰蓝、深灰、中蓝、浅蓝、更浅蓝
custom_color_sequence = ["#2c3e50", "#808b96", "#273746", "#1b4f72", "#5499C7", "#A9CCE3"]
# 如果要精确匹配图例顺序，可以这样做：
# characteristic_order = characteristic_cols # 或者 df_melted['Characteristic'].unique()
# color_map = {char: color for char, color in zip(characteristic_order, custom_color_sequence)}

fig = px.bar(df_melted,
             y='Continent',              # Y轴为大洲
             x='Value',                  # X轴为特征的平均值
             color='Characteristic',     # 根据特征进行颜色编码，并创建图例
             orientation='h',            # 'h' 表示水平条形图
             title='Continent Characteristics',
             color_discrete_sequence=custom_color_sequence, # 使用自定义颜色
             # category_orders={"Characteristic": characteristic_cols} # (可选) 控制图例中特征的顺序
            )

# 更新布局 (与图片中的样式类似)
fig.update_layout(
    title_font_size=24,
    plot_bgcolor='white',  # 图表区域背景色
    paper_bgcolor='white', # 整个图像的背景色
    xaxis_title="Average Contribution to Happiness Score", # 添加X轴标题
    yaxis_title="Continent", # 添加Y轴标题 (尽管水平条形图的Y轴标签在左侧)
    legend_title_text='Characteristic', # 图例标题
    # barmode='stack' # px.bar 默认就是堆叠，如果 color 参数被设置
)

# --- 6. 显示图表 ---
print("尝试显示图表...")
try:
    fig.show() # 默认渲染器已在脚本开头设置
    print("图表已显示。")
except Exception as e:
    print(f"显示图表时发生错误: {e}")

print("\n脚本执行完毕。")