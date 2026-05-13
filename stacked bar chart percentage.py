import pandas as pd
import plotly.express as px
import plotly.io as pio
import os
import pycountry_convert as pc

# --- 0. 设置 Plotly 渲染器 (可选) ---
pio.renderers.default = "browser" # 或者 "vscode"

# --- 1. 读取数据 ---
FILE_PATH = "WHR2023.csv"
try:
    df = pd.read_csv(FILE_PATH)
    print(f"成功从 '{FILE_PATH}' 读取数据。")
except FileNotFoundError:
    print(f"错误: 文件 '{FILE_PATH}' 未找到。当前工作目录: {os.getcwd()}")
    exit()

# --- 2. 数据预处理 ---
columns_to_check_na = [
    'Country name',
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

country_name_map_initial = {
    'Taiwan Province of China': 'Taiwan', 'Kosovo': 'Kosovo',
    'Hong Kong S.A.R. of China': 'Hong Kong', 'Congo (Brazzaville)': 'Congo',
    'Turkiye': 'Turkey', 'Congo (Kinshasa)': 'Democratic Republic of the Congo'
}
df_processed = df_cleaned.copy()
df_processed['Country name'] = df_processed['Country name'].replace(country_name_map_initial)

def country_to_continent_name(country_name):
    try:
        country_alpha2 = pc.country_name_to_country_alpha2(country_name, cn_name_format="default")
        continent_code = pc.country_alpha2_to_continent_code(country_alpha2)
        return pc.convert_continent_code_to_continent_name(continent_code)
    except: # pylint: disable=bare-except
        if country_name == "Kosovo": return 'Europe'
        return "Unknown"

df_processed['Continent'] = df_processed['Country name'].apply(country_to_continent_name)
df_processed.loc[df_processed['Country name'] == 'Congo', 'Continent'] = 'Africa'
df_processed.loc[df_processed['Country name'] == 'Democratic Republic of the Congo', 'Continent'] = 'Africa'
df_processed = df_processed[df_processed['Continent'] != "Unknown"].dropna(subset=['Continent'])

if df_processed.empty:
    print("错误：添加大洲信息并过滤后，DataFrame 为空。")
    exit()
print("\n大洲信息已添加并处理。")

# --- 3. 计算每个大洲的特征平均值 ---
characteristic_cols = [
    'Explained by: Log GDP per capita', 'Explained by: Social support',
    'Explained by: Healthy life expectancy', 'Explained by: Freedom to make life choices',
    'Explained by: Generosity', 'Explained by: Perceptions of corruption'
]
continent_characteristic_mean = df_processed.groupby('Continent')[characteristic_cols].mean()

# --- 4. 计算每个特征在各大洲的占比 ---
# 4.1 计算每个大洲的各项解释因素的总和
continent_characteristic_mean['Total Explained'] = continent_characteristic_mean[characteristic_cols].sum(axis=1)

# 4.2 计算每个特征的百分比
df_percentage = continent_characteristic_mean.copy() # 创建副本以存储百分比
for col in characteristic_cols:
    df_percentage[col] = (df_percentage[col] / df_percentage['Total Explained']) # * 100 如果想要0-100的百分比

# 移除 'Total Explained' 列，因为它不参与堆叠，只用于计算
df_percentage = df_percentage.drop(columns=['Total Explained'])

print("\n已计算各大洲各特征的贡献百分比:")
print(df_percentage.head())


# --- 5. 转换百分比数据为长格式 (Melt) 以便绘图 ---
df_melted_percentage = df_percentage.reset_index().melt(
    id_vars=['Continent'],
    var_name='Characteristic',
    value_name='Percentage' # 值现在是百分比
)
print("\n百分比数据已转换为长格式 (melted):")
print(df_melted_percentage.head())


# --- 6. 创建 100% 堆叠条形图 (百分比) ---
print("\n正在创建百分比堆叠条形图...")
if df_melted_percentage.empty:
    print("错误：Melted Percentage DataFrame 为空，无法创建图表。")
    exit()

custom_color_sequence = ["#2c3e50", "#808b96", "#273746", "#1b4f72", "#5499C7", "#A9CCE3"]

fig_percentage = px.bar(df_melted_percentage,
                        y='Continent',
                        x='Percentage',         # X轴现在是百分比
                        color='Characteristic',
                        orientation='h',
                        title='Percentage Contribution of Characteristics to Explained Happiness by Continent',
                        color_discrete_sequence=custom_color_sequence,
                        # text='Percentage' # (可选) 在条形上显示百分比数值
                       )

# 更新布局
fig_percentage.update_layout(
    title_font_size=20, # 调整标题字体大小
    plot_bgcolor='white',
    paper_bgcolor='white',
    xaxis_title="Percentage Contribution (%)", # X轴标题
    yaxis_title="Continent",
    legend_title_text='Characteristic',
    # 确保 X 轴刻度是百分比格式 (如果值是 0-1)
    xaxis_tickformat='.0%', # 将 0.25 显示为 25%
    # 对于 100% 堆叠条形图，barmode 应该是 'stack' (px.bar 默认行为当 color 被设置)
    # 如果要确保条形充满整个宽度 (代表100%), Plotly Express 的 px.bar
    # 本身不直接提供一个 "normalized" 或 "100% stack" 的模式。
    # 我们通过预先计算百分比来达到这个效果。
    # 每个大洲的总 X 值应该接近 1.0 (或 100 如果你乘以了100)。
)

# (可选) 如果想在每个条形段上显示百分比文本
# fig_percentage.update_traces(texttemplate='%{x:.0%}', textposition='inside')


# --- 7. 显示图表 ---
print("尝试显示图表...")
try:
    fig_percentage.show()
    print("图表已显示。")
except Exception as e:
    print(f"显示图表时发生错误: {e}")

print("\n脚本执行完毕。")