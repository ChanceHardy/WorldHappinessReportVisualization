import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
import os # 用于文件路径检查

# --- 0. 假设你已经有了 df (加载自 WHR2023.csv) ---
# 为了使代码可独立运行，我们先创建一个示例 df (如果实际使用，请注释掉这部分)
# 并确保它有与你分析中相似的列名
try:
    # 尝试加载你的实际数据文件
    FILE_PATH = "WHR2023.csv" # 确保文件路径正确
    df = pd.read_csv(FILE_PATH)
    print(f"成功从 '{FILE_PATH}' 读取数据。")

    # 定义用于聚类的列 (与你之前的代码一致)
    feature_columns = [
        'Ladder score',
        'Explained by: Log GDP per capita',
        'Explained by: Social support',
        'Explained by: Healthy life expectancy',
        'Explained by: Freedom to make life choices',
        'Explained by: Generosity',
        'Explained by: Perceptions of corruption'
    ]
    # 处理这些列中的缺失值 (对于聚类很重要)
    df_for_clustering = df.dropna(subset=feature_columns).copy()

    if df_for_clustering.empty:
        print("错误：在选择的特征列上移除缺失值后，没有数据可用于聚类。")
        exit()

    X = df_for_clustering[feature_columns]
    print(f"选择了 {len(feature_columns)} 个特征进行聚类，数据行数: {len(X)}")

except FileNotFoundError:
    print(f"错误: 文件 '{FILE_PATH}' 未找到。当前工作目录: {os.getcwd()}")
    print("将使用示例数据。请确保你的 WHR2023.csv 文件在正确的位置。")
    # 示例数据 (如果文件未找到)
    data_example = {
        'Ladder score': [7.8, 7.6, 7.5, 6.0, 5.0, 4.0, 3.0, 7.0, 6.5, 5.5],
        'Explained by: Log GDP per capita': [1.9, 1.8, 1.7, 1.2, 1.0, 0.8, 0.5, 1.5, 1.3, 1.1],
        'Explained by: Social support': [1.6, 1.5, 1.5, 1.1, 0.9, 0.7, 0.4, 1.4, 1.2, 1.0],
        'Explained by: Healthy life expectancy': [0.9, 0.9, 0.8, 0.6, 0.5, 0.4, 0.2, 0.8, 0.7, 0.55],
        'Explained by: Freedom to make life choices': [0.7, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.6, 0.55, 0.45],
        'Explained by: Generosity': [0.1, 0.2, 0.15, 0.0, -0.1, -0.05, 0.05, 0.12, 0.08, 0.02],
        'Explained by: Perceptions of corruption': [0.5, 0.4, 0.3, 0.1, 0.05, 0.2, 0.15, 0.45, 0.35, 0.25]
    }
    df_for_clustering = pd.DataFrame(data_example) # 用 df_for_clustering 统一变量名
    X = df_for_clustering # X 现在是示例数据
    print(f"使用了示例数据进行聚类，数据行数: {len(X)}")


# --- 1. 标准化数据 ---
print("\n正在标准化数据...")
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X) # X 应该是只包含数值特征的 DataFrame 或 NumPy 数组
print("数据标准化完成。")

# --- 2. 使用肘部法则确定最佳聚类数量 ---
print("\n正在运行肘部法则以确定最佳 K 值...")
wcss = [] # Within-Cluster Sum of Squares (簇内平方和)
k_range = range(1, 11) # 尝试从 1 到 10 个簇

for i in k_range:
    # 在 scikit-learn >= 1.2, n_init 默认是 'auto' 如果 init='k-means++'
    # 对于旧版本或为了明确，可以设置 n_init=10
    # KMeans 的 n_init 参数在较新版本中默认为 'auto'，这通常是好的。
    # 如果遇到 FutureWarning 或希望明确控制，可以设置 n_init=10。
    kmeans = KMeans(n_clusters=i, init='k-means++', random_state=42, n_init='auto')
    kmeans.fit(X_scaled)
    wcss.append(kmeans.inertia_) # inertia_ 属性就是 WCSS
    print(f"当 K={i}, WCSS={kmeans.inertia_:.2f}")

print("肘部法则计算完成。")

# --- 3. 绘制肘部法则图 ---
print("\n正在绘制肘部法则图...")
plt.figure(figsize=(10, 6)) # 设置图像大小
plt.plot(k_range, wcss, marker='o', linestyle='-') # 添加标记和线条样式
plt.title('Elbow Method for Optimal K', fontsize=15)
plt.xlabel('Number of clusters (K)', fontsize=12)
plt.ylabel('WCSS (Within-Cluster Sum of Squares)', fontsize=12)
plt.xticks(k_range) # 确保X轴显示所有尝试的K值
plt.grid(True) # 添加网格线，方便观察
plt.show()

print("\n脚本执行完毕。请观察肘部图，找到 WCSS 下降趋势明显变缓的“肘部”点，该点对应的 K 值即为推荐的最佳聚类数量。")