import os
import array
import random
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import statsmodels.api as sm
from deap import base, creator, tools, algorithms
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from joblib import Parallel, delayed
from tkinter import Tk
from tkinter.filedialog import askopenfilename
from tqdm import tqdm
from sklearn.metrics import mean_absolute_error
import time

# 隐藏主窗口并弹出文件选择对话框
Tk().withdraw()
file_path = askopenfilename(filetypes=[("CSV or Excel files", "*.csv *.xlsx")])
if not file_path:
    print("No file selected.")
    exit()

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

# ========== 遗传算法特征选择部分 ==========

fitness_weights = -1.0  # 使用负值最小化目标

# 复制数据
X_ga = X.astype(float).copy()
y_ga = y.astype(float).copy()
X_features = X_ga.columns.to_list()

try:
    del creator.FitnessMax
    del creator.Individual
except Exception:
    pass

creator.create("FitnessMax", base.Fitness, weights=(fitness_weights,))
creator.create("Individual", array.array, typecode='b', fitness=creator.FitnessMax)

try:
    del toolbox
except Exception:
    pass

toolbox = base.Toolbox()
toolbox.register("attr_bool", random.randint, 0, 1)
toolbox.register("individual", tools.initRepeat, creator.Individual, toolbox.attr_bool, len(X_features))
toolbox.register("population", tools.initRepeat, list, toolbox.individual)

# 定义评估函数
def evalMany(individuals):
    ind_list = [list(i) for i in list(individuals)]
    ret = []
    for ind in ind_list:
        cols_select = [i == 1 for i in list(ind)]
        if sum(cols_select) == 0:
            # 如果没有特征被选择, 返回一个高的BIC惩罚
            ret.append((1e10,))
            continue
        lin_mod = sm.OLS(y_ga, X_ga.loc[:, cols_select], hasconst=True).fit()
        ret.append((lin_mod.bic,))
    return ret

def joblib_map(f, njobs, *iters):
    return Parallel(n_jobs=njobs)(delayed(f)(*args) for args in zip(*iters))

def selElitistAndTournament(individuals, k_tournament, k_elitist=0, tournsize=3):
    return tools.selBest(individuals, k_elitist) + tools.selTournament(individuals, k_tournament, tournsize)

# 超参数
population_size = 500
crossover_probability = 0.7
individual_mutation_probability = 0.3
gene_mutation_probability = 0.05
tournament_size = 3
elite_size = 1
n_jobs = os.cpu_count()

toolbox.register("map_multi", joblib_map)
toolbox.register("evaluate", evalMany)
toolbox.register("mate", tools.cxTwoPoint)
toolbox.register("mutate", tools.mutFlipBit, indpb=gene_mutation_probability)
toolbox.register("select", selElitistAndTournament, k_tournament=population_size - elite_size, k_elitist=elite_size, tournsize=tournament_size)

random.seed(0)
population = toolbox.population(n=population_size)
hall_of_fame = tools.HallOfFame(1)
objective_runs_ga = 0

# 评估个体
invalid_ind = [ind for ind in population if not ind.fitness.valid]
fitnesses_nested = toolbox.map_multi(toolbox.evaluate, n_jobs, np.array_split(invalid_ind, n_jobs))
objective_runs_ga += len(invalid_ind)
fitnesses = [fit for sublist in fitnesses_nested for fit in sublist]
for ind, fit in zip(invalid_ind, fitnesses):
    ind.fitness.values = fit

hall_of_fame.update(population)

n_gen = 200
best_objective_per_gen_ga = np.full(n_gen, np.nan)
best_objective_ga = np.nan
best_generation_ga = 0
gene_values_mean = np.zeros((n_gen, len(X_features)))
gene_maes = np.full(n_gen, np.nan)
time_to_best_ga = np.inf

# 开始遗传算法
iterator = tqdm(range(1, n_gen + 1), desc='generation')
t_start = time.time()
for gen in iterator:
    t_start_loop = time.time()
    offspring = toolbox.select(population)
    offspring = algorithms.varAnd(offspring, toolbox, crossover_probability, individual_mutation_probability)
    invalid_ind = [ind for ind in offspring if not ind.fitness.valid]
    fitnesses_nested = toolbox.map_multi(toolbox.evaluate, n_jobs, np.array_split(invalid_ind, n_jobs))
    objective_runs_ga += len(invalid_ind)
    fitnesses = [fit for sublist in fitnesses_nested for fit in sublist]
    for ind, fit in zip(invalid_ind, fitnesses):
        ind.fitness.values = fit
    hall_of_fame.update(offspring)
    population[:] = offspring

    t_end_loop = time.time()
    gene_values_mean[gen - 1, :] = np.array(population).mean(axis=0)
    if gen >= 2:
        gene_maes[gen - 1] = mean_absolute_error(gene_values_mean[gen - 2, :], gene_values_mean[gen - 1, :])
    best_individual_ga = tools.selBest(population, 1)[0]
    best_objective_per_gen_ga[gen - 1] = best_individual_ga.fitness.values[0]
    if best_objective_ga is np.nan or fitness_weights * best_individual_ga.fitness.values[0] > fitness_weights * best_objective_ga:
        best_objective_ga = best_individual_ga.fitness.values[0]
        best_generation_ga = gen
        time_to_best_ga = t_end_loop - t_start

g_completed_ga = gen
best_individual_ga = list(hall_of_fame[0])
best_features_ga = [X_features[i] for i, val in enumerate(best_individual_ga) if val == 1]
best_objective_ga = sm.OLS(y_ga, X_ga[best_features_ga], hasconst=True).fit().bic

# 输出筛选结果
print(f'best objective:  {best_objective_ga}')
print(f'best generation: {best_generation_ga}')
print(f'objective runs:  {objective_runs_ga}')
print(f'time to best:    {time_to_best_ga:.3f} sec')
print(f'best features:   {best_features_ga}')

# 保存特征选择结果
selected_features_path = os.path.join(save_dir, 'selected_features.csv')
pd.DataFrame(best_features_ga, columns=["Selected Features"]).to_csv(selected_features_path, index=False)

# 保存筛选出的特征在原始数据中的值
selected_data = df.loc[:, [df.columns[0], df.columns[1]] + best_features_ga]
selected_data.to_csv(os.path.join(save_dir, 'selected_data.csv'), index=False)

# 可视化
gvm_df = pd.DataFrame(gene_values_mean, columns=X_features, index=range(1, gene_values_mean.shape[0] + 1)).iloc[:g_completed_ga]
x_ticks = list(range(1, g_completed_ga + 1, max(1, round(g_completed_ga / 20)))) + [g_completed_ga]

fig, ax = plt.subplots(3, 1, sharex=True, figsize=(12, 18))
sns.heatmap(gvm_df.T, vmin=0, vmax=1, cmap='viridis', cbar_kws={'label': 'Mean Gene Values'}, ax=ax[0])
ax[0].set_ylabel('Feature')
ax[0].set_xlabel('')
ax[0].set_title('Gene Value Mean Over Generations (0: Exclude, 1: Include)')

ax[1].plot(range(1, g_completed_ga + 1), best_objective_per_gen_ga[:g_completed_ga])
ax[1].set_ylabel('Best BIC Value')
ax[1].set_title('Best BIC Value Over Generations')
ax[1].set_xticks(x_ticks)

ax[2].plot(range(1, g_completed_ga + 1), gene_maes[:g_completed_ga])
ax[2].set_ylabel('Mean Absolute Error')
ax[2].set_xlabel('Generation')
ax[2].set_title('Gene Value MAE Between Generations')
ax[2].set_xticks(x_ticks)

plt.tight_layout()
visualization_path = os.path.join(save_dir, 'gene_values_visualization.png')
plt.savefig(visualization_path)
plt.show()

print(f"Gene value visualization saved to {visualization_path}")