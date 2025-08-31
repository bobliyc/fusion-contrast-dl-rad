import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from tkinter import Tk
from tkinter.filedialog import askopenfilename
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import ElasticNet, ElasticNetCV
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import RepeatedKFold
import os
import matplotlib.ticker as ticker

# 隐藏主窗口并弹出文件选择对话框
Tk().withdraw()
file_path = askopenfilename(filetypes=[("CSV or Excel files", "*.csv *.xlsx")])
if not file_path:
    print("No file selected.")
else:
    # 创建保存图片的文件夹路径
    save_dir = "新弹性网络回归"
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)

    # 读取文件
    if file_path.endswith('.csv'):
        df = pd.read_csv(file_path)
    elif file_path.endswith('.xlsx'):
        df = pd.read_excel(file_path)

    # 将第一列作为目标变量，第二列保留，第三列到最后一列作为特征
    y = df.iloc[:, 0]
    extra_column = df.iloc[:, 1]  # 保存原始文件的第二列
    X = df.iloc[:, 2:]

    # 划分训练集和测试集
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    # 标准化数据
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # 设定弹性网络模型并进行交叉验证以选择最佳超参数
    elastic_net_cv = ElasticNetCV(
        l1_ratio=np.linspace(0.1, 1, 10),
        alphas=np.logspace(-4, 4, 100),
        cv=RepeatedKFold(n_splits=10, n_repeats=3, random_state=42),
        max_iter=10000,
        random_state=42
    )
    elastic_net_cv.fit(X_train_scaled, y_train)

    # 输出最佳的 alpha 和 l1_ratio 值
    best_alpha = elastic_net_cv.alpha_
    best_l1_ratio = elastic_net_cv.l1_ratio_
    print("Best alpha:", best_alpha)
    print("Best l1_ratio:", best_l1_ratio)

    # 获取特征系数并筛选出非零特征
    feature_coef = elastic_net_cv.coef_
    selected_features = X.columns[feature_coef != 0]
    print("Selected features:")
    print(selected_features)

    # 将被保留下来的特征及其对应的系数保存到 Excel 文件
    selected_features_with_coefficients = pd.Series(feature_coef[feature_coef != 0], index=selected_features)
    selected_features_with_coefficients.to_excel(os.path.join(save_dir, 'elastic_net特征系数.xlsx'), sheet_name='Selected Features')

    # 计算测试集的均方误差
    y_pred = elastic_net_cv.predict(X_test_scaled)
    mse = mean_squared_error(y_test, y_pred)
    print(f"\nMean Squared Error on Test Set: {mse}")

    # 在原始数据中保留被选择的特征、目标变量、和第二列，并输出到一个新的 Excel 文件中
    selected_data = df[selected_features]
    selected_data.insert(0, 'Group', y)  # 将目标变量列名改为 'Group'
    selected_data.insert(1, df.columns[1], extra_column)  # 保留原始文件的第二列到新文件的第二列
    selected_data.to_excel(os.path.join(save_dir, 'elastic_net-回归特征矩阵.xlsx'), index=False, sheet_name='Selected Data')

    # 绘制非零特征的系数条形图
    plt.figure(figsize=(10, 6), dpi=1200)
    plt.barh(selected_features, feature_coef[feature_coef != 0])
    plt.xlabel('Feature Coefficients')
    plt.ylabel('Features')
    plt.title('Elastic Net Feature Selection Results')
    plt.gca().xaxis.set_major_formatter(ticker.FormatStrFormatter('%.2f'))
    plt.tight_layout()
    coef_plot_path = os.path.join(save_dir, 'Feature_Coefficients.pdf')
    plt.savefig(coef_plot_path, format='pdf', bbox_inches='tight')
    plt.close()

    # 绘制 Elastic Net 系数路径图
    plt.figure(figsize=(12, 8), dpi=1200)
    elastic_net_path = ElasticNet(
        l1_ratio=best_l1_ratio,
        max_iter=10000,
        random_state=42
    )

    alphas, coefs, _ = elastic_net_path.path(X_train_scaled, y_train, alphas=np.logspace(-4, 4, 100))
    
    # 绘制路径图
    for coef in coefs:
        plt.plot(alphas, coef)
    plt.xscale('log')
    plt.xlabel('Alpha')
    plt.ylabel('Coefficients')
    plt.title('Elastic Net Coefficients Path')
    plt.axvline(best_alpha, color='red', linestyle='--', label=f'Best Alpha: {best_alpha:.4f}')
    plt.legend()
    plt.gca().invert_xaxis()  # 使得 alpha 从大到小排列
    plt.tight_layout()
    coef_path_plot_path = os.path.join(save_dir, 'Elastic_Net_Coefficients_Path.pdf')
    plt.savefig(coef_path_plot_path, format='pdf', bbox_inches='tight')
    plt.close()

    print(f"所有图像已保存到文件夹：{save_dir}")