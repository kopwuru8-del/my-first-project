"""
数据预处理模块
Step 1: 读取所有文件，预处理，构造监督学习面板样本
"""
import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')

# 设置随机种子
np.random.seed(42)

def load_and_preprocess():
    """加载所有Excel文件并进行预处理"""
    print("=== 数据预处理开始 ===")
    
    # 1. 读取死亡率数据
    print("1. 读取死亡率数据...")
    mx_df = pd.read_excel('Age-Specific Mortality Rate.xlsx')
    # 重命名列
    mx_df = mx_df.rename(columns={'year\\age': 'year'})
    # 设置年份为索引
    mx_df = mx_df.set_index('year')
    # 年龄列：65-89岁，共25个年龄
    ages = list(range(65, 90))  # 65-89 inclusive
    # 确保列名是整数类型
    mx_df.columns = [int(col) if str(col).isdigit() else col for col in mx_df.columns]
    # 只保留年龄列
    mx_df = mx_df[ages]
    
    # 转换为小数（除以1000）
    mx_df = mx_df / 1000.0
    print(f"  死亡率数据形状: {mx_df.shape} (年份×年龄)")
    
    # 2. 读取宏观经济指标
    print("2. 读取宏观经济指标...")
    macro_df = pd.read_excel('Macroeconomic Indicators.xlsx')
    # 检查列名
    print(f"  原始列名: {macro_df.columns.tolist()}")
    # 重命名列
    macro_df = macro_df.rename(columns={
        '\tyear': 'year',
        'GDP_Growth_Rate': 'gdp_g',
        'Elderly_Population_Proportion': 'old_r',
        'Health_Care_Expenditure_Proportion': 'health_r',
        'dummy_variable': 'covid_d'
    })
    macro_df = macro_df.set_index('year')
    print(f"  宏观经济数据形状: {macro_df.shape}")
    
    # 3. 读取利率数据
    print("3. 读取利率数据...")
    ir_df = pd.read_excel('1-Year Treasury Bond Yield to Maturity.xlsx')
    ir_df = ir_df.rename(columns={
        'Year': 'year',
        '1_year_treasury_bond_ytm': 'r'
    })
    ir_df = ir_df.set_index('year')
    # 转换为小数（百分比除以100）
    ir_df['r'] = ir_df['r'] / 100.0
    print(f"  利率数据形状: {ir_df.shape}")
    
    # 4. 读取人口比例数据（2023年）
    print("4. 读取人口比例数据...")
    pop_df = pd.read_excel('2023 National Age-Specific Population Proportion.xlsx')
    pop_df = pop_df.rename(columns={
        'year': 'age',
        'Age_Specific_Population_Proportion': 'weight'
    })
    # 确保年龄列是整数
    pop_df['age'] = pop_df['age'].astype(int)
    pop_df = pop_df.set_index('age')
    # 归一化权重（确保和为1）
    pop_df['weight'] = pop_df['weight'] / pop_df['weight'].sum()
    print(f"  人口权重数据形状: {pop_df.shape}")
    
    # 5. 检查并插值缺失值
    print("5. 处理缺失值...")
    # 死亡率数据插值（线性插值）
    mx_df_interp = mx_df.interpolate(method='linear', axis=0, limit_direction='both')
    # 检查是否还有缺失值
    if mx_df_interp.isna().any().any():
        print(f"  警告: 死亡率数据仍有 {mx_df_interp.isna().sum().sum()} 个缺失值，使用前向填充")
        mx_df_interp = mx_df_interp.ffill().bfill()
    
    # 宏观数据插值
    macro_df_interp = macro_df.interpolate(method='linear', axis=0, limit_direction='both')
    
    # 利率数据插值
    ir_df_interp = ir_df.interpolate(method='linear', axis=0, limit_direction='both')
    
    # 6. 计算对数死亡率
    print("6. 计算对数死亡率...")
    ln_mx_df = np.log(mx_df_interp)
    # 将无穷大替换为NaN然后插值（避免log(0)）
    ln_mx_df = ln_mx_df.replace([np.inf, -np.inf], np.nan)
    ln_mx_df = ln_mx_df.interpolate(method='linear', axis=0, limit_direction='both')
    
    # 7. Z-score标准化（基于1996-2018年训练集）
    print("7. Z-score标准化...")
    train_years = list(range(1996, 2019))  # 1996-2018
    test_years = list(range(2019, 2024))   # 2019-2023
    
    # 对每个年龄的对数死亡率进行标准化
    ln_mx_standardized = pd.DataFrame(index=ln_mx_df.index, columns=ln_mx_df.columns)
    age_means = {}
    age_stds = {}
    
    for age in ages:
        train_values = ln_mx_df.loc[train_years, age].values
        mean_val = np.nanmean(train_values)
        std_val = np.nanstd(train_values)
        age_means[age] = mean_val
        age_stds[age] = std_val
        ln_mx_standardized[age] = (ln_mx_df[age] - mean_val) / std_val
    
    # 对宏观变量进行标准化
    macro_standardized = pd.DataFrame(index=macro_df_interp.index, columns=macro_df_interp.columns)
    macro_means = {}
    macro_stds = {}
    
    for col in ['gdp_g', 'old_r', 'health_r']:
        train_values = macro_df_interp.loc[train_years, col].values
        mean_val = np.nanmean(train_values)
        std_val = np.nanstd(train_values)
        macro_means[col] = mean_val
        macro_stds[col] = std_val
        macro_standardized[col] = (macro_df_interp[col] - mean_val) / std_val
    
    # covid_d 不需要标准化
    macro_standardized['covid_d'] = macro_df_interp['covid_d']
    
    # 8. 构造监督学习面板样本
    print("8. 构造监督学习面板样本...")
    window_length = 8  # 时间窗口长度=8年
    
    # 准备特征矩阵X和目标矩阵y
    X_list = []
    y_list = []
    years_list = []
    
    # 年份范围：1996到2023，但需要窗口+1
    all_years = sorted(ln_mx_standardized.index.tolist())
    
    for i in range(len(all_years) - window_length):
        start_year = all_years[i]
        end_year = all_years[i + window_length - 1]
        target_year = all_years[i + window_length]
        
        # 输入特征：25个年龄的标准化ln_mx + 3个宏观变量 + 1个虚拟变量
        ln_mx_window = ln_mx_standardized.loc[start_year:end_year, ages].values.flatten()  # 8×25=200
        macro_window = macro_standardized.loc[target_year, ['gdp_g', 'old_r', 'health_r', 'covid_d']].values  # 4
        
        # 合并特征
        features = np.concatenate([ln_mx_window, macro_window])  # 200+4=204
        # 实际上应该是29维？论文说"共29维"：25个年龄 + 3个宏观 + 1个虚拟变量 = 29
        # 但时间窗口是8年，所以应该是8×25 + 3 + 1 = 204维
        # 这里按照论文描述，可能理解有误。我们按照204维处理。
        
        # 目标：下一年的25个年龄标准化ln_mx
        target = ln_mx_standardized.loc[target_year, ages].values
        
        X_list.append(features)
        y_list.append(target)
        years_list.append(target_year)
    
    X = np.array(X_list)
    y = np.array(y_list)
    years = np.array(years_list)
    
    print(f"  样本数量: {X.shape[0]}")
    print(f"  输入特征维度: {X.shape[1]} (8年×25个年龄 + 4个宏观变量 = 204)")
    print(f"  输出维度: {y.shape[1]} (25个年龄)")
    
    # 9. 划分训练集和测试集
    print("9. 划分训练集和测试集...")
    train_mask = years < 2019
    test_mask = years >= 2019
    
    X_train, y_train = X[train_mask], y[train_mask]
    X_test, y_test = X[test_mask], y[test_mask]
    years_train, years_test = years[train_mask], years[test_mask]
    
    print(f"  训练集: {X_train.shape[0]} 个样本 (年份: {years_train.min()}-{years_train.max()})")
    print(f"  测试集: {X_test.shape[0]} 个样本 (年份: {years_test.min()}-{years_test.max()})")
    
    # 10. 保存预处理结果
    print("10. 保存预处理结果...")
    import pickle
    import os
    
    os.makedirs('results', exist_ok=True)
    
    preprocessed_data = {
        'mx_df': mx_df_interp,  # 原始死亡率（小数）
        'ln_mx_df': ln_mx_df,  # 对数死亡率
        'ln_mx_standardized': ln_mx_standardized,  # 标准化对数死亡率
        'macro_df': macro_df_interp,  # 原始宏观数据
        'macro_standardized': macro_standardized,  # 标准化宏观数据
        'ir_df': ir_df_interp,  # 利率数据
        'pop_df': pop_df,  # 人口权重
        'ages': ages,
        'train_years': train_years,
        'test_years': test_years,
        'X_train': X_train,
        'y_train': y_train,
        'X_test': X_test,
        'y_test': y_test,
        'years_train': years_train,
        'years_test': years_test,
        'age_means': age_means,
        'age_stds': age_stds,
        'macro_means': macro_means,
        'macro_stds': macro_stds,
        'window_length': window_length
    }
    
    with open('results/preprocessed_data.pkl', 'wb') as f:
        pickle.dump(preprocessed_data, f)
    
    print("=== 数据预处理完成 ===")
    return preprocessed_data

if __name__ == '__main__':
    data = load_and_preprocess()