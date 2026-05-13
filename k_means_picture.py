import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
import os # 用于文件路径检查
# import numpy as np # 如果要手动设置刻度会用到，现在不需要了

# --- 0. 假设你已经有了 df (加载自 WHR2023.csv) 和 'Cluster' 列 ---
# (示例数据加载和聚类部分与之前相同，此处省略以保持简洁，
# 请确保你的 df_plot 已经准备好并包含了 'Cluster' 列)
try:
    FILE_PATH = "WHR2023.csv"
    df = pd.read_csv(FILE_PATH)
    print(f"成功从 '{FILE_PATH}' 读取数据。")

    feature_columns_for_clustering = [
        'Ladder score', 'Explained by: Log GDP per capita', 'Explained by: Social support',
        'Explained by: Healthy life expectancy', 'Explained by: Freedom to make life choices',
        'Explained by: Generosity', 'Explained by: Perceptions of corruption'
    ]
    df_for_clustering = df.dropna(subset=feature_columns_for_clustering).copy()

    if df_for_clustering.empty:
        print("错误：在选择的特征列上移除缺失值后，没有数据可用于聚类。")
        exit()

    X = df_for_clustering[feature_columns_for_clustering]
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    chosen_k = 3
    kmeans_model = KMeans(n_clusters=chosen_k, init='k-means++', random_state=42, n_init='auto')
    kmeans_model.fit(X_scaled)
    df_for_clustering['Cluster'] = kmeans_model.labels_
    df_plot = df_for_clustering

except FileNotFoundError:
    print(f"错误: 文件 '{FILE_PATH}' 未找到。当前工作目录: {os.getcwd()}")
    print("将使用示例数据。请确保你的 WHR2023.csv 文件在正确的位置。")
    # 此处省略示例数据创建代码，请参考前一个回答
    # 确保 df_plot 被正确初始化（即使是示例数据）
    # 为简单起见，如果文件未找到，我们这里直接退出
    exit()


# --- 1. 设置绘图变量和图形大小 ---
variables_to_plot = [
    'Explained by: Log GDP per capita', 'Explained by: Social support',
    'Explained by: Healthy life expectancy', 'Explained by: Freedom to make life choices',
    'Explained by: Generosity', 'Explained by: Perceptions of corruption'
]

required_plot_cols = variables_to_plot + ['Ladder score', 'Cluster']
missing_cols = [col for col in required_plot_cols if col not in df_plot.columns]
if missing_cols:
    print(f"错误: DataFrame 'df_plot' 中缺少以下用于绘图的列: {missing_cols}")
    exit()

print("\n正在设置绘图变量和图形大小...")
fig, axes = plt.subplots(2, 3, figsize=(18, 10)) # 调整figsize以获得更好的整体观感
print("子图网格已创建。")

# --- 2. 循环遍历每个变量并创建带状图 (Stripplot) ---
print("\n正在循环绘制每个变量的带状图...")
for var_name, ax_obj in zip(variables_to_plot, axes.flatten()):
    print(f"  正在绘制 '{var_name}' vs 'Ladder score' (按 Cluster 着色)...")
    sns.stripplot(
        x=df_plot[var_name],
        y=df_plot["Ladder score"],
        hue=df_plot['Cluster'],
        ax=ax_obj,
        jitter=True,
        dodge=True,
        palette="deep",
        s=5
    )
    ax_obj.set_xlabel(var_name, fontsize=11)
    ax_obj.set_ylabel("Ladder score", fontsize=11)

    # --- 关键修改：移除 X 轴刻度和标签 ---
    ax_obj.set_xticks([]) # 设置X轴刻度位置为空列表，从而移除刻度和标签

    # Y 轴刻度标签大小
    ax_obj.tick_params(axis='y', labelsize=9)
    
    # 图例
    handles, labels = ax_obj.get_legend_handles_labels()
    if handles:
      ax_obj.legend(handles, labels, title='Cluster', fontsize=9, title_fontsize=10)

print("所有带状图绘制完成。")

# --- 3. 添加总标题和调整布局 ---
print("\n正在添加总标题并调整布局...")
plt.suptitle('Factors Affecting Happiness Score by Cluster', fontsize=20, y=1.00)
# tight_layout 现在主要调整子图间距和与总标题的间距
plt.tight_layout(rect=[0, 0.03, 1, 0.97])
print("布局调整完成。")

# --- 4. 显示图形 ---
print("\n尝试显示图形...")
try:
    plt.show()
    print("图形已显示。")
except Exception as e:
    print(f"显示图形时发生错误: {e}")
    print("请确保 Matplotlib 和 Seaborn 已正确安装，并且你的环境支持图形显示。")

print("\n脚本执行完毕。")