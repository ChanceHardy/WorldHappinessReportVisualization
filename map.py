import pandas as pd
import numpy as np
import pycountry_convert as pc
import plotly.express as px
import plotly.io as pio
import os

# --- 1. 读取数据 ---
FILE_PATH = "WHR2023.csv"
try:
    df = pd.read_csv(FILE_PATH)
    print(f"成功从 '{FILE_PATH}' 读取数据。")
except FileNotFoundError:
    print(f"错误: 文件 '{FILE_PATH}' 未找到。当前工作目录: {os.getcwd()}")
    exit()

# --- 2. 数据预处理 ---
original_rows = len(df)
df = df.dropna() # 处理缺失值
print(f"\n处理缺失值：原始行数 {original_rows}，删除含NA值后剩余行数 {len(df)}。")

# 2.1 标准化国家名称 (来自你的成功案例)
country_dict = {
    'Taiwan Province of China': 'Taiwan',
    'Kosovo': 'Republic of Kosovo', # 使用你在成功案例中使用的名称
    'Hong Kong S.A.R. of China': 'Hong Kong',
    'Congo (Brazzaville)': 'The Republic of the Congo', # 使用你在成功案例中使用的名称
    'Turkiye': 'Turkey',
    'Congo (Kinshasa)': 'Democratic Republic of the Congo' # 使用你在成功案例中使用的名称
}
df['Country name'] = df['Country name'].replace(country_dict)
print("\n国家名称已根据你的字典替换。")

# 2.2 添加 'Continent' 列 (来自你的成功案例)
def get_continent(country):
    try:
        country_code = pc.country_name_to_country_alpha2(country, cn_name_format="default")
        continent_code = pc.country_alpha2_to_continent_code(country_code)
        continent_name = pc.convert_continent_code_to_continent_name(continent_code)
        return continent_name
    except: # pylint: disable=bare-except
        return "Unknown"

df['Continent'] = df['Country name'].apply(get_continent)

# 手动修正 'Unknown' 大洲 (来自你的成功案例)
df.loc[df['Country name'] == 'Republic of Kosovo', 'Continent'] = 'Europe'
df.loc[df['Country name'] == 'The Republic of the Congo', 'Continent'] = 'Africa'
# 你可能还需要为 'Democratic Republic of the Congo' 添加手动修正，如果 get_continent 返回 'Unknown'
if 'Democratic Republic of the Congo' in df['Country name'].values:
    if df.loc[df['Country name'] == 'Democratic Republic of the Congo', 'Continent'].iloc[0] == 'Unknown':
        df.loc[df['Country name'] == 'Democratic Republic of the Congo', 'Continent'] = 'Africa'
        print("手动为 'Democratic Republic of the Congo' 设置了 Continent 为 Africa。")


unknown_continents_after_manual_fix = df[df['Continent'] == "Unknown"]['Country name'].unique()
if len(unknown_continents_after_manual_fix) > 0:
    print(f"\n警告: 手动修正后，以下国家的大洲仍为 'Unknown': {list(unknown_continents_after_manual_fix)}")
else:
    print("\n所有国家的大洲信息已处理 (部分为手动修正)。")

# --- 3. 创建 Choropleth 地图 ---
print("\n正在创建 Choropleth 地图 (使用 'country names' 模式)...")
if not df.empty:
    fig = px.choropleth(df,
                        locations="Country name",        # 使用你处理后的国家名称列
                        locationmode='country names',    # 依赖 Plotly 内置的名称匹配
                        color="Ladder score",
                        hover_name="Country name",
                        hover_data=["Continent", "Logged GDP per capita", "Social support"],
                        title="World Happiness Report: Ladder score by Country",
                        color_continuous_scale=px.colors.sequential.Teal,
                       )

    fig.update_layout(
        title_x=0.5,
        geo=dict(
            showframe=False,
            showcoastlines=True,
            projection_type='natural earth'
        )
    )

    # --- 4. 显示图表 (强制使用浏览器渲染器进行测试) ---
    try:
        print("\n尝试在浏览器中显示图表...")
        fig.show(renderer="browser")
        print("图表已发送至浏览器。")
    except Exception as e_general:
        print(f"\n在浏览器中显示图表时发生错误: {e_general}")
else:
    print("\nDataFrame 为空，无法创建地图。")

print("\n脚本执行完毕。")
print("如果地图仍然空白或国家缺失很多，强烈建议转向使用 ISO-3 代码模式。")