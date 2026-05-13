import pandas as pd
import plotly.express as px
import plotly.io as pio
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
import os
import pycountry # 用于转换为 ISO 代码

# --- 0. 设置 Plotly 渲染器 ---
pio.renderers.default = "browser"

# --- 1. 数据加载和聚类 (保持不变，确保 df_plot 包含 'Cluster' 和国家标识) ---
try:
    FILE_PATH = "WHR2023.csv"
    df_original = pd.read_csv(FILE_PATH)
    print(f"成功从 '{FILE_PATH}' 读取数据。")

    feature_columns_for_clustering = [
        'Ladder score', 'Explained by: Log GDP per capita', 'Explained by: Social support',
        'Explained by: Healthy life expectancy', 'Explained by: Freedom to make life choices',
        'Explained by: Generosity', 'Explained by: Perceptions of corruption'
    ]
    df_plot = df_original.dropna(subset=feature_columns_for_clustering + ['Country name']).copy()

    country_name_map = {
        'Taiwan Province of China': 'Taiwan', 'Kosovo': 'Kosovo',
        'Hong Kong S.A.R. of China': 'Hong Kong', 'Congo (Brazzaville)': 'Congo',
        'Turkiye': 'Turkey', 'Congo (Kinshasa)': 'Democratic Republic of the Congo'
    }
    df_plot['Country name'] = df_plot['Country name'].replace(country_name_map)

    X = df_plot[feature_columns_for_clustering]
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    chosen_k = 3
    kmeans_model = KMeans(n_clusters=chosen_k, init='k-means++', random_state=42, n_init='auto')
    kmeans_model.fit(X_scaled)
    df_plot['Cluster'] = kmeans_model.labels_.astype(str)
    print(f"\n聚类完成，已添加 'Cluster' 列并转换为字符串类型。 K={chosen_k}")

except FileNotFoundError:
    print(f"错误: 文件 '{FILE_PATH}' 未找到。无法继续。")
    exit()
except Exception as e:
    print(f"数据加载或聚类过程中发生错误: {e}")
    exit()


# --- 2. 将国家名称转换为 ISO Alpha-3 代码 ---
print("\n正在尝试将国家名称转换为 ISO Alpha-3 代码...")

# 全局列表，用于收集转换失败的国家名
failed_to_convert_iso = []

def get_iso_alpha3(country_name_str):
    """尝试将国家名称转换为 ISO Alpha-3 代码，并记录失败的名称"""
    manual_map = {
        "Congo": "COG",
        "Democratic Republic of the Congo": "COD",
        "Kosovo": None, # 保持为 None，因为 Plotly 可能无法渲染 'XKX'
        "Taiwan": "TWN", # 使用 'TWN'，Plotly 通常能识别
        # 在这里根据需要添加更多手动映射
        # 例如: "Czechia": "CZE" (如果 pycountry 无法识别 'Czechia' 但能识别 'Czech Republic')
    }
    if country_name_str in manual_map:
        return manual_map[country_name_str]
    try:
        # 尝试精确匹配或模糊匹配
        country_obj = pycountry.countries.search_fuzzy(country_name_str)
        if country_obj: # search_fuzzy 返回一个列表，取第一个结果
            return country_obj[0].alpha_3
        else: # 如果 search_fuzzy 返回空列表
            failed_to_convert_iso.append(country_name_str) # 记录失败的名称
            return None
    except LookupError: # 如果 search_fuzzy 内部也找不到，它会抛出 LookupError
        failed_to_convert_iso.append(country_name_str) # 记录失败的名称
        return None
    except Exception as e_iso: # 捕获其他可能的转换错误
        print(f"  转换 '{country_name_str}' 时发生意外错误: {e_iso}")
        failed_to_convert_iso.append(country_name_str)
        return None

df_plot['ISO_Alpha3'] = df_plot['Country name'].apply(get_iso_alpha3)

# 打印出所有转换失败的国家名称 (去重后)
if failed_to_convert_iso:
    unique_failed_names = sorted(list(set(failed_to_convert_iso))) # 去重并排序
    print(f"\n警告: 以下 {len(unique_failed_names)} 个国家名称未能转换为 ISO Alpha-3 代码:")
    for name in unique_failed_names:
        print(f"  - '{name}'")
    print("请检查这些名称，并在 get_iso_alpha3 函数的 manual_map 中为它们添加正确的 ISO Alpha-3 代码。")
else:
    print("所有国家名称已成功尝试转换为 ISO Alpha-3 代码 (可能部分为 None)。")


df_mappable = df_plot.dropna(subset=['ISO_Alpha3'])
if df_mappable.empty and not df_plot.empty : # 确保原始df_plot不为空
    print("错误: 没有国家可以成功映射到 ISO 代码，无法创建地图。请检查转换逻辑。")
    # 不要在这里退出，允许脚本继续，但地图可能是空的
elif df_plot.empty:
    print("错误: df_plot 为空，无法进行后续操作。")
    exit()


# --- 3. 创建按聚类着色的 Choropleth 地图 (保持不变) ---
print("\n正在创建按聚类着色的世界地图...")
cluster_colors = px.colors.qualitative.Plotly

fig_cluster_map = px.choropleth(
    df_mappable, # 使用包含有效ISO代码的DataFrame
    locations="ISO_Alpha3",
    locationmode='ISO-3',
    color="Cluster",
    hover_name="Country name",
    hover_data={"ISO_Alpha3": False, "Cluster": True, "Ladder score": True},
    title=f"World Map Colored by Country Clusters (K={chosen_k})",
    color_discrete_map={
        "0": cluster_colors[0], "1": cluster_colors[1], "2": cluster_colors[2],
    },
    projection="natural earth"
)
fig_cluster_map.update_layout(title_x=0.5, geo=dict(showframe=False, showcoastlines=True), legend_title_text='Cluster')

# --- 4. 显示图表 (保持不变) ---
print("\n尝试显示地图...")
try:
    fig_cluster_map.show()
    print("地图已发送至浏览器。")
except Exception as e:
    print(f"显示地图时发生错误: {e}")

print("\n脚本执行完毕。")