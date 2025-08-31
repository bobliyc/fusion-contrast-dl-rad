import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from tkinter import Tk
from tkinter.filedialog import askopenfilename
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Lasso, LassoCV
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import RepeatedKFold
import os
import networkx as nx
from sklearn.ensemble import RandomForestRegressor
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from tkinter import Tk
from tkinter.filedialog import askopenfilename
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Lasso, LassoCV
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import RepeatedKFold
import os
import networkx as nx
from boruta import BorutaPy

# 弹出文件选择对话框
Tk().withdraw()  # 隐藏主窗口
file_path = askopenfilename(filetypes=[("CSV or Excel files", "*.csv *.xlsx")])
if not file_path:
    print("No file selected.")
else:
    # 创建保存图片的文件夹路径
    save_dir = "新lasso回归"
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)

    # 读取文件
    if file_path.endswith('.csv'):
        df = pd.read_csv(file_path)
    elif file_path.endswith('.xlsx'):
        df = pd.read_excel(file_path)
    
    # 将第一列作为目标变量，第三列到最后一列作为特征
    y = df.iloc[:, 0]
    X = df.iloc[:, 2:]

    # 划分训练集和测试集
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    # 标准化数据
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # 训练Lasso模型
    lasso = Lasso(alpha=0.1)
    lasso.fit(X_train_scaled, y_train)

    # 打印Lasso模型的系数
    coefficients = pd.Series(lasso.coef_, index=X.columns)
    selected_features = coefficients[coefficients != 0].index
    print("Selected features:")
    print(selected_features)

    # 输出被保留下来的特征及其对应的系数到Excel文件
    selected_features_with_coefficients = coefficients[coefficients != 0]
    selected_features_with_coefficients.to_excel('./新lasso回归/lasso特征系数.xlsx', sheet_name='Selected Features')

    # 计算测试集的均方误差
    y_pred = lasso.predict(X_test_scaled)
    mse = mean_squared_error(y_test, y_pred)
    print(f"\nMean Squared Error on Test Set: {mse}")

    # 使用交叉验证的 LassoCV
    feature_names = X.columns
    alphas = np.logspace(-4, 0, 50)
    lasso_cv = LassoCV(alphas=alphas, cv=RepeatedKFold(n_splits=10, n_repeats=3, random_state=42), random_state=42)
    lasso_cv.fit(X_train_scaled, y_train)

    # 计算均方误差路径和标准差
    mse_path = lasso_cv.mse_path_.mean(axis=1)
    mse_std = lasso_cv.mse_path_.std(axis=1)
    best_alpha_index = np.argmin(mse_path)
    best_alpha = lasso_cv.alphas_[best_alpha_index]
    one_se_index = np.where(mse_path <= mse_path[best_alpha_index] + mse_std[best_alpha_index])[0][0]
    one_se_alpha = lasso_cv.alphas_[one_se_index]

    print(f"Best alpha (λ_min): {best_alpha}")
    print(f"1-SE rule alpha (λ_1se): {one_se_alpha}")

    # 绘制MSE vs Alpha图并保存
    plt.figure(figsize=(10, 6))
    plt.errorbar(lasso_cv.alphas_, mse_path, yerr=mse_std, fmt='o', color='red', ecolor='gray', capsize=3)
    plt.axvline(lasso_cv.alphas_[best_alpha_index], linestyle='--', color='black', label=r'$\lambda_{min}$')
    plt.axvline(lasso_cv.alphas_[one_se_index], linestyle='--', color='blue', label=r'$\lambda_{1se}$')
    plt.xscale('log')
    plt.xlabel('Alpha (α) value', fontsize=14)
    plt.ylabel('Mean Squared Error (MSE)', fontsize=14)
    plt.title('Lasso Regression: MSE vs Alpha (α) value', fontsize=16)
    plt.xticks(rotation=45)
    plt.legend(fontsize=12)
    plt.tight_layout()
    mse_alpha_path = os.path.join(save_dir, "MSE_vs_Alpha.png")
    plt.savefig(mse_alpha_path)
    plt.close()

    # 绘制Lasso路径图并保存
    coefs = []
    for a in alphas:
        lasso = Lasso(alpha=a, max_iter=10000)
        lasso.fit(X_train_scaled, y_train)
        coefs.append(lasso.coef_)

    plt.figure(figsize=(10, 6))
    ax = plt.gca()
    ax.plot(np.log10(alphas), coefs)
    plt.xlabel('Log Lambda', fontsize=14)
    plt.ylabel('Coefficients', fontsize=14)
    plt.title('Lasso Paths', fontsize=16)
    plt.axis('tight')
    plt.tight_layout()
    lasso_path = os.path.join(save_dir, "Lasso_Paths.png")
    plt.savefig(lasso_path)
    plt.close()

    print(f"所有图像已保存到文件夹：{save_dir}")

    # 定义Boruta和Lasso选择的特征
    boruta_features = list(X.columns)  # 使用从第三列到最后一列的特征
    lasso_features = list(selected_features)

    # 创建集合用于求交集
    boruta_set = set(boruta_features)
    lasso_set = set(lasso_features)
    intersection = boruta_set.intersection(lasso_set)
    boruta_only = boruta_set - intersection
    lasso_only = lasso_set - intersection

    # 创建一个新的文件夹用于保存Lasso结合Boruta的结果
    combined_save_dir = "lasso结合boruta"
    if not os.path.exists(combined_save_dir):
        os.makedirs(combined_save_dir)

    # 创建图
    G = nx.Graph()

    # 添加节点和边
    for feature in boruta_only:
        G.add_edge('Boruta', feature, color='lightcoral')
    for feature in lasso_only:
        G.add_edge('Lasso', feature, color='lightblue')
    for feature in intersection:
        G.add_edge('Boruta', feature, color='lightcoral')
        G.add_edge('Lasso', feature, color='lightblue')

    # 获取边的颜色
    edge_colors = [data['color'] for _, _, data in G.edges(data=True)]

    # 设置节点的颜色
    node_colors = []
    for node in G.nodes():
        if node == 'Boruta':
            node_colors.append('lightcoral')
        elif node == 'Lasso':
            node_colors.append('lightblue')
        elif node in boruta_only:
            node_colors.append('lightcoral')
        elif node in lasso_only:
            node_colors.append('lightblue')
        elif node in intersection:
            node_colors.append('plum')

    # 绘制图形并保存
    plt.figure(figsize=(10, 10))
    pos = nx.spring_layout(G, seed=42)
    nx.draw_networkx(
        G, 
        pos, 
        edge_color=edge_colors, 
        node_color=node_colors, 
        with_labels=True, 
        node_size=1000, 
        font_size=20, 
        edgecolors='none'
    )
    plt.title('Feature Selection by Boruta and Lasso', fontsize=16)
    plt.tight_layout()
    combined_graph_path = os.path.join(combined_save_dir, "Boruta_Lasso_Feature_Selection.png")
    plt.savefig(combined_graph_path)
    plt.close()

    print(f"Lasso结合Boruta的特征选择图已保存到文件夹：{combined_save_dir}")

    # 输出交集、仅Boruta和仅Lasso选择的特征到Excel文件
    with pd.ExcelWriter(os.path.join(combined_save_dir, "lasso_boruta_features.xlsx")) as writer:
        pd.Series(list(intersection), name="Intersection Features").to_excel(writer, sheet_name="Intersection", index=False)
        pd.Series(list(boruta_only), name="Boruta Only Features").to_excel(writer, sheet_name="Boruta Only", index=False)
        pd.Series(list(lasso_only), name="Lasso Only Features").to_excel(writer, sheet_name="Lasso Only", index=False)

    print(f"Lasso结合Boruta的特征选择结果已保存到Excel文件：{combined_save_dir}/lasso_boruta_features.xlsx")
    # 在原始数据中保留交集特征和目标变量，并输出到一个新的 Excel 文件中
    intersection_features = list(intersection)  # 转换为列表
    selected_data = df[intersection_features]  # 提取交集特征的特征矩阵
    selected_data.insert(0, df.columns[1], df.iloc[:, 1])  # 插入第二列到第一列的位置
    selected_data.insert(0, 'Target', y)  # 将目标变量插入为最前列
    # 保存交集特征矩阵到Excel文件
    intersection_save_path = os.path.join(combined_save_dir, "lasso_boruta_intersection_features.xlsx")
    selected_data.to_excel(intersection_save_path, index=False)
    from boruta import BorutaPy
    
    # 使用Boruta算法进行特征选择并计算重要性
# 使用Boruta算法进行特征选择
# 使用Boruta算法进行特征选择
# 使用 Boruta 进行特征选择
    rf = RandomForestRegressor(n_jobs=-1, max_depth=5, random_state=42)
    boruta_selector = BorutaPy(rf, n_estimators='auto', random_state=42)
    boruta_selector.fit(X_train_scaled, y_train)

    # 提取所有特征的支持情况和排名
    boruta_support = boruta_selector.support_
    boruta_ranking = boruta_selector.ranking_

    # 将特征支持情况和排名转为 DataFrame
    boruta_feature_importance = pd.DataFrame({
        'Feature': X.columns,
        'Support': boruta_support.astype(int),
        'Ranking': boruta_ranking
    })

    # 按照排名从低到高排序
    boruta_feature_importance.sort_values(by='Ranking', inplace=True)

    # 绘制支持特征的柱状图
    plt.figure(figsize=(12, 8))
    plt.bar(boruta_feature_importance['Feature'], boruta_feature_importance['Support'], color='lightcoral')
    plt.title("Feature Selection by Boruta", fontsize=24)
    plt.xlabel("Features", fontsize=20)
    plt.ylabel("Selection (1=Selected, 0=Not Selected)", fontsize=20)
    plt.xticks(rotation=90)
    plt.tight_layout()
    boruta_importance_path = os.path.join(combined_save_dir, "Boruta_Feature_Selection.png")
    plt.savefig(boruta_importance_path)
    plt.close()