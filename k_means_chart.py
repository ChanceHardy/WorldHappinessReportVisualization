import pandas as pd
import plotly.express as px
import plotly.io as pio # 如果需要设置渲染器
from sklearn.cluster import KMeans # 仅为上下文，假设聚类已完成
from sklearn.preprocessing import StandardScaler # 仅为上下文
import os # 用于文件路径检查

# --- 0. 设置 Plotly 渲染器 (可选，根据你的环境调整) ---
# pio.renderers.default = "vscode"
pio.renderers.default = "browser" # 推荐用于 .py 脚本的初始测试


# --- 1. 假设你已经有了 df (加载自 WHR2023.csv) 并完成了聚类 ---
# 为了使代码可独立运行，我们先创建一个模拟的 df_processed 和 Cluster_grouped
# (如果实际使用，请注释掉这部分，并确保你的 df_processed 和 Cluster_grouped 已准备好)
try:
    FILE_PATH = "WHR2023.csv"
    df_original = pd.read_csv(FILE_PATH)
    print(f"成功从 '{FILE_PATH}' 读取数据。")

    feature_columns_for_clustering = [
        'Ladder score', 'Explained by: Log GDP per capita', 'Explained by: Social support',
        'Explained by: Healthy life expectancy', 'Explained by: Freedom to make life choices',
        'Explained by: Generosity', 'Explained by: Perceptions of corruption'
    ]
    # 使用副本进行操作，避免修改原始df
    df_processed = df_original.dropna(subset=feature_columns_for_clustering).copy()

    if df_processed.empty:
        print("错误：在选择的特征列上移除缺失值后，没有数据可用于聚类。")
        exit()

    X = df_processed[feature_columns_for_clustering]
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    chosen_k = 3
    kmeans_model = KMeans(n_clusters=chosen_k, init='k-means++', random_state=42, n_init='auto')
    kmeans_model.fit(X_scaled)
    df_processed['Cluster'] = kmeans_model.labels_ # 将聚类标签添加到 df_processed

    # 定义用于聚合的特征列 (解释因素)
    characteristic_cols_for_grouping = [
        'Explained by: Log GDP per capita',
        'Explained by: Social support',
        'Explained by: Healthy life expectancy',
        'Explained by: Freedom to make life choices',
        'Explained by: Generosity',
        'Explained by: Perceptions of corruption'
    ]
    # 计算每个聚类的特征平均值
    Cluster_grouped = df_processed.groupby(['Cluster'])[characteristic_cols_for_grouping].mean().reset_index()
    print("\n每个聚类的特征平均值 (Cluster_grouped):")
    print(Cluster_grouped)


except FileNotFoundError:
    print(f"错误: 文件 '{FILE_PATH}' 未找到。当前工作目录: {os.getcwd()}")
    print("将使用示例 Cluster_grouped 数据。")
    # 示例 Cluster_grouped 数据 (如果文件未找到或前面的步骤失败)
    data_cluster_grouped_example = {
        'Cluster': [0, 1, 2],
        'Explained by: Log GDP per capita': [0.945935, 1.551971, 1.953048],
        'Explained by: Social support': [0.786109, 1.312377, 1.446524],
        'Explained by: Healthy life expectancy': [0.194043, 0.426855, 0.543857],
        'Explained by: Freedom to make life choices': [0.430696, 0.575290, 0.669381],
        'Explained by: Generosity': [0.161978, 0.129087, 0.186571],
        'Explained by: Perceptions of corruption': [0.105174, 0.099768, 0.390429]
    }
    Cluster_grouped = pd.DataFrame(data_cluster_grouped_example)
    print("\n使用了示例 Cluster_grouped 数据:")
    print(Cluster_grouped)


if Cluster_grouped.empty:
    print("错误: Cluster_grouped DataFrame 为空，无法创建图表。")
    exit()

# --- 2. 转换 Cluster_grouped 数据为长格式 (Melt) 以便绘图 ---
# .reset_index() 不是必须的，因为 Cluster_grouped 在 groupby 后 reset_index() 已经有 'Cluster' 作为列了
# 如果 Cluster_grouped 的 'Cluster' 列是索引，则需要 .reset_index()
print("\n正在转换 Cluster_grouped 数据为长格式 (melted)...")
df_melted_cluster_char = Cluster_grouped.melt(
    id_vars=['Cluster'],       # 保持不变的列 (标识符变量)
    var_name='Characteristic', # 新的包含原始列名（特征）的列的名称
    value_name='Value'         # 新的包含原始值的列的名称
)
print("数据已转换为长格式:")
print(df_melted_cluster_char.head())


# --- 3. 创建堆叠条形图 ---
print("\n正在创建聚类特征堆叠条形图...")
if df_melted_cluster_char.empty:
    print("错误：Melted DataFrame 为空，无法创建图表。")
    exit()

# 自定义颜色序列 (与你图片中的颜色对应)
# 顺序应与 characteristic_cols_for_grouping 中的列顺序一致，或者与 df_melted_cluster_char['Characteristic'].unique() 的顺序一致
# 图片中的颜色顺序大概是：深蓝, 中灰蓝, 深灰, 中蓝, 浅蓝, 更浅蓝 (这里有6个特征)
# 你的图片图例中有一个 "index" 项，但在 Cluster_grouped 中并没有这个特征，颜色也会少一个。
# 我将使用图片中显示的6个特征的颜色。
custom_color_sequence_cluster = ["#2c3e50", "#808b96", "#273746", "#1b4f72", "#5499C7", "#A9CCE3"]
# 确保颜色数量与特征数量匹配 (这里是6个 "Explained by: ..." 特征)

fig_cluster_char = px.bar(df_melted_cluster_char,
                          y='Cluster',              # Y轴为聚类编号 (0, 1, 2)
                          x='Value',                # X轴为特征的平均值
                          color='Characteristic',   # 根据特征进行颜色编码，并创建图例
                          orientation='h',          # 'h' 表示水平条形图
                          title='Cluster Characteristics',
                          color_discrete_sequence=custom_color_sequence_cluster, # 使用自定义颜色
                          # (可选) 控制图例中特征的顺序，使其与 characteristic_cols_for_grouping 一致
                          category_orders={"Characteristic": characteristic_cols_for_grouping}
                         )

# 更新布局 (与你图片中的样式类似)
fig_cluster_char.update_layout(
    title_font_size=24,
    plot_bgcolor='white',  # 图表区域背景色
    paper_bgcolor='white', # 整个图像的背景色
    xaxis_title="Average Contribution Value", # X轴标题
    yaxis_title="Cluster",                 # Y轴标题
    # Y轴刻度设置为整数 0, 1, 2 (如果KMeans标签是这样的话)
    yaxis=dict(
        tickmode='array',
        tickvals=sorted(df_melted_cluster_char['Cluster'].unique()), # 确保刻度与实际聚类标签一致
        ticktext=[str(c) for c in sorted(df_melted_cluster_char['Cluster'].unique())]
    ),
    legend_title_text='Characteristic', # 图例标题
)

# --- 4. 显示图表 ---
print("尝试显示图表...")
try:
    fig_cluster_char.show() # 默认渲染器已在脚本开头设置
    print("图表已显示。")
except Exception as e:
    print(f"显示图表时发生错误: {e}")

print("\n脚本执行完毕。")