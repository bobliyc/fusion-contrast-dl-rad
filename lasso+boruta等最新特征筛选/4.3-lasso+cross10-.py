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
# 弹出文件选择对话框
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

    # 为两个 alpha 值进行特征选择
    lasso_best_alpha = Lasso(alpha=best_alpha, max_iter=10000)
    lasso_best_alpha.fit(X_train_scaled, y_train)
    selected_features_best = [feature_names[i] for i in np.where(lasso_best_alpha.coef_ != 0)[0]]
    print(f"Selected features with λ_min: {selected_features_best}")

    lasso_one_se_alpha = Lasso(alpha=one_se_alpha, max_iter=10000)
    lasso_one_se_alpha.fit(X_train_scaled, y_train)
    selected_features_one_se = [feature_names[i] for i in np.where(lasso_one_se_alpha.coef_ != 0)[0]]
    print(f"Selected features with λ_1se: {selected_features_one_se}")

    # 输出被保留下来的特征及其对应的系数到Excel文件
    selected_features_with_coefficients = coefficients[coefficients != 0]
    selected_features_with_coefficients.to_excel('./新lasso回归/lasso特征系数.xlsx', sheet_name='Selected Features')

    # 在原始数据中保留被选择的特征和目标变量，并输出到一个新的 Excel 文件中
    selected_data = df[selected_features]
    selected_data.insert(0, 'Target', y)
    selected_data.to_excel('./新lasso回归/lasso-回归特征矩阵.xlsx', index=False, sheet_name='Selected Data')

    # 绘制MSE vs Alpha图并保存
    plt.figure(figsize=(10, 6))
    plt.errorbar(lasso_cv.alphas_, mse_path, yerr=mse_std, fmt='o', color='red', ecolor='gray', capsize=3)
    plt.axvline(lasso_cv.alphas_[best_alpha_index], linestyle='--', color='black', label=r'$\lambda_{min}$')
    plt.axvline(lasso_cv.alphas_[one_se_index], linestyle='--', color='blue', label=r'$\lambda_{1se}$')
    plt.xscale('log')
    plt.xlabel('Alpha (α) value', fontsize=14)  # 设置x轴标签字体大小
    plt.ylabel('Mean Squared Error (MSE)', fontsize=14)  # 设置y轴标签字体大小
    plt.title('Lasso Regression: MSE vs Alpha (α) value', fontsize=16)  # 设置标题字体大小
    plt.xticks(rotation=45)
    plt.legend(fontsize=12)
    plt.tight_layout()
    mse_alpha_path = os.path.join(save_dir, "MSE_vs_Alpha.png")
    plt.savefig(mse_alpha_path)
    plt.close()  # 关闭图像窗口

    # 绘制Lasso路径图并保存
    coefs = []
    for a in alphas:
        lasso = Lasso(alpha=a, max_iter=10000)
        lasso.fit(X_train_scaled, y_train)
        coefs.append(lasso.coef_)

    plt.figure(figsize=(10, 6))
    ax = plt.gca()
    ax.plot(np.log10(alphas), coefs)
    plt.xlabel('Log Lambda', fontsize=14)  # 设置x轴标签字体大小
    plt.ylabel('Coefficients', fontsize=14)  # 设置y轴标签字体大小
    plt.title('Lasso Paths', fontsize=16)  # 设置标题字体大小
    plt.axis('tight')
    plt.tight_layout()
    lasso_path = os.path.join(save_dir, "Lasso_Paths.png")
    plt.savefig(lasso_path)
    plt.close()  # 关闭图像窗口

    print(f"所有图像已保存到文件夹：{save_dir}")
