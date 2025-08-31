import os
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import r2_score
from group_lasso import GroupLasso
from sklearn.preprocessing import StandardScaler
plt.rcParams['font.sans-serif'] = ['SimHei']  # 用来正常显示中文标签
plt.rcParams['axes.unicode_minus'] = False  # 用来正常显示负号
np.random.seed(0)
GroupLasso.LOG_LOSSES = True
# 如果文件夹不存在，创建一个
figures = []
if not os.path.exists("selected_features"):
    os.mkdir("selected_features")
# 创建一个存储结果的DataFrame
results_df = pd.DataFrame(columns=["Filename", "变量数量", "选定的变量数量", "R^2"])

# 获取代码所在目录下的所有.xlsx文件
xlsx_files = [f for f in os.listdir() if f.endswith('.xlsx')]

for xlsx_file in xlsx_files:
    # 1. Load Excel data
    df = pd.read_excel(xlsx_file)

    # 2. Extract data from dataframe
    X = df.iloc[:, 2:].values 
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)# 获取除前两列之外的所有列
    y = df['Group'].values.reshape(-1, 1)  # 预测 'Group'

    # 3. 对每个特征进行分组
    groups = np.array(list(range(X.shape[1]))).reshape(-1, 1)

    # 使用GroupLasso模型
    gl = GroupLasso(
        groups=groups.flatten(),  # Make sure to flatten the groups array
        group_reg=1e-3,
        l1_reg=0,
        frobenius_lipschitz=True,
        scale_reg="inverse_group_size",
        subsampling_scheme=1,
        supress_warning=True,
        n_iter=1000,
        tol=1e-9,
    )
    gl.fit(X, y)

    yhat = gl.predict(X)
    sparsity_mask = gl.sparsity_mask_
    w_hat = gl.coef_

    # 计算性能指标
    R2 = r2_score(y, yhat)

    # 打印结果
    print(f"变量数量: {len(sparsity_mask)}")
    print(f"选定的变量数量: {sparsity_mask.sum()}")
    print(f"R^2: {R2}")
    # 计算95%置信区间
    fig1 = plt.figure(figsize=(8, 6))
    ci = 1.96 * (gl.losses_/np.sqrt(len(gl.losses_)))
# 调整画图的美观性并添加95%置信区间
    plt.figure(figsize=(8, 6))
    plt.plot(w_hat, ".", markersize=10, label="估计的权重", color="skyblue")
    plt.fill_between(range(len(gl.losses_)), gl.losses_ - ci, gl.losses_ + ci, color="skyblue", alpha=0.8)
    plt.legend()
    plt.title("回归系数")
    plt.grid(True)
    plt.tight_layout()
    fig2 = plt.figure(figsize=(8, 6))
    plt.figure(figsize=(8, 6))
    plt.plot(gl.losses_, color="salmon")
    plt.fill_between(range(len(gl.losses_)), gl.losses_ - ci, gl.losses_ + ci, color="salmon", alpha=0.8)
    plt.title("损失图")
    plt.ylabel("均方误差")
    plt.xlabel("迭代次数")
    plt.grid(True)
    plt.tight_layout()
    #plt.show()

        # 获取具有非零系数的特征
    selected_features = df.columns[2:][sparsity_mask]
    selected_data = df[selected_features]

# 保存选定的特征到新的Excel文件
    output_filename = os.path.join("selected_features", 'selected_features_' + os.path.splitext(xlsx_file)[0] + '.xlsx')
    selected_data.to_excel(output_filename, index=False)
        # 将结果存储到results_df
    results_df = results_df.append({
        "Filename": xlsx_file,
        "变量数量": len(sparsity_mask),
        "选定的变量数量": sparsity_mask.sum(),
        "R^2": R2
    }, ignore_index=True)
    # 将results_df保存为Excel
    results_df.to_excel("results_summary.xlsx", index=False)
        # 获取GroupLasso的系数
    coefs = gl.coef_.flatten()

    # 只选择非零系数
    non_zero_coefs = coefs[coefs != 0]

    # 对非零系数进行排序
    sorted_indices = np.argsort(non_zero_coefs)
    sorted_coefs = non_zero_coefs[sorted_indices]

    # 设置X轴的值为特征的索引
    x_values = np.arange(len(sorted_coefs))
    fig3 = plt.figure(figsize=(8, 6))
    # 画柱状图
    plt.figure(figsize=(8, 6))
    plt.bar(x_values, sorted_coefs, color=np.where(sorted_coefs > 0, 'firebrick', 'lightblue'), edgecolor='black', alpha=0.8)
    plt.xticks(x_values, sorted_indices, rotation=45, ha='right', va='top')

    # 设置Y轴的范围
    if sorted_coefs.min() >= 0:
        plt.ylim([sorted_coefs.max() * (-0.5), sorted_coefs.max() * 1.1])
    elif sorted_coefs.max() <= 0:
        plt.ylim([sorted_coefs.min() * 1.1, sorted_coefs.min() * (-0.5)])
    else:
        plt.ylim([sorted_coefs.min() * 1.1, sorted_coefs.max() * 1.1])

    plt.ylabel('weight')
    figures.extend([fig1, fig2, fig3])
    # 保存图形
    plt.savefig(f'GroupLasso-Feature_Coefficients_{os.path.splitext(xlsx_file)[0]}.pdf', dpi=300)
    plt.savefig(f'GroupLasso-Feature_Coefficients_{os.path.splitext(xlsx_file)[0]}.svg', dpi=300)
for fig in figures:
    fig.show()