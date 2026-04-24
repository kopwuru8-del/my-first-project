"""
Lee-Carter死亡率预测模型
Step 2: 使用SVD估计参数，预测2024-2053年死亡率
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import pickle
import os
from scipy import stats

# 设置随机种子
np.random.seed(42)

def lee_carter_analysis():
    """执行Lee-Carter分析"""
    print("=== Lee-Carter模型分析开始 ===")
    
    # 加载预处理数据
    with open('results/preprocessed_data.pkl', 'rb') as f:
        data = pickle.load(f)
    
    mx_df = data['mx_df']  # 原始死亡率（小数）
    ln_mx_df = data['ln_mx_df']  # 对数死亡率
    ages = data['ages']
    train_years = data['train_years']
    test_years = data['test_years']
    
    print(f"死亡率数据形状: {mx_df.shape}")
    print(f"年龄范围: {min(ages)}-{max(ages)}岁")
    print(f"训练年份: {min(train_years)}-{max(train_years)}")
    print(f"测试年份: {min(test_years)}-{max(test_years)}")
    
    # 1. Lee-Carter模型：ln(m_x,t) = a_x + b_x * k_t + ε_x,t
    print("\n1. 使用SVD估计Lee-Carter参数...")
    
    # 使用训练集数据（1996-2018）
    ln_mx_train = ln_mx_df.loc[train_years].values  # 23×25
    
    # 计算a_x：各年龄对数死亡率的平均值
    a_x = np.mean(ln_mx_train, axis=0)  # 25个年龄
    
    # 中心化矩阵：Z = ln(m_x,t) - a_x
    Z = ln_mx_train - a_x
    
    # 奇异值分解
    U, S, Vt = np.linalg.svd(Z, full_matrices=False)
    
    # 估计b_x和k_t
    # 根据Lee-Carter标准方法：b_x = V[0,:] * sign(sum(V[0,:]))
    # k_t = U[:,0] * S[0] * sign(sum(V[0,:]))
    b_x = Vt[0, :].copy()
    k_t = U[:, 0] * S[0]
    
    # 确保b_x的和为正（标准化约束）
    if np.sum(b_x) < 0:
        b_x = -b_x
        k_t = -k_t
    
    # 对k_t进行二次标准化：使k_t的和为0
    k_t = k_t - np.mean(k_t)
    
    print(f"  a_x形状: {a_x.shape}")
    print(f"  b_x形状: {b_x.shape}")
    print(f"  k_t形状: {k_t.shape}")
    print(f"  b_x范围: [{b_x.min():.4f}, {b_x.max():.4f}]")
    print(f"  k_t范围: [{k_t.min():.4f}, {k_t.max():.4f}]")
    
    # 2. 对k_t拟合带漂移的随机游走模型
    print("\n2. 对k_t拟合带漂移的随机游走模型...")
    k_t_series = pd.Series(k_t, index=train_years)
    
    # 计算漂移项θ和波动率σ
    k_t_diff = np.diff(k_t)
    theta = np.mean(k_t_diff)  # 漂移项
    sigma = np.std(k_t_diff)   # 波动率
    
    print(f"  漂移项θ = {theta:.6f}")
    print(f"  波动率σ = {sigma:.6f}")
    
    # 3. 预测2024-2053年的k_t
    print("\n3. 预测2024-2053年的k_t...")
    forecast_years = list(range(2024, 2054))  # 2024-2053
    n_forecast = len(forecast_years)
    
    # 从最后一个训练年k_t开始预测
    k_t_last = k_t[-1]
    k_t_forecast = []
    
    for i in range(n_forecast):
        # 随机游走：k_{t+1} = k_t + θ + ε, ε ~ N(0, σ^2)
        # 使用期望值（忽略随机项）进行点预测
        k_t_next = k_t_last + theta
        k_t_forecast.append(k_t_next)
        k_t_last = k_t_next
    
    k_t_forecast = np.array(k_t_forecast)
    
    # 4. 预测死亡率
    print("\n4. 预测死亡率...")
    # 训练期拟合值
    ln_mx_fitted = np.outer(k_t, b_x) + a_x
    mx_fitted = np.exp(ln_mx_fitted)
    
    # 预测期
    ln_mx_forecast = np.outer(k_t_forecast, b_x) + a_x
    mx_forecast = np.exp(ln_mx_forecast)
    
    # 创建预测数据框
    forecast_df = pd.DataFrame(mx_forecast, index=forecast_years, columns=ages)
    
    # 5. 在测试集上评估模型
    print("\n5. 在测试集上评估模型...")
    ln_mx_test = ln_mx_df.loc[test_years].values
    
    # 使用训练期估计的k_t进行外推（测试期k_t需要预测）
    # 首先预测测试期的k_t（2019-2023）
    k_t_test = []
    k_t_current = k_t[-1]
    
    for i in range(len(test_years)):
        k_t_next = k_t_current + theta
        k_t_test.append(k_t_next)
        k_t_current = k_t_next
    
    k_t_test = np.array(k_t_test)
    
    # 计算测试期预测值
    ln_mx_test_pred = np.outer(k_t_test, b_x) + a_x
    mx_test_pred = np.exp(ln_mx_test_pred)
    
    # 计算MAPE（对数尺度）
    def calculate_mape(true, pred):
        """计算平均绝对百分比误差"""
        # 避免除零
        mask = true != 0
        if np.sum(mask) == 0:
            return np.nan
        return np.mean(np.abs((true[mask] - pred[mask]) / true[mask])) * 100
    
    # 整体MAPE
    mape_overall = calculate_mape(ln_mx_test, ln_mx_test_pred)
    
    # 分年龄段MAPE
    age_groups = {
        '65-74': list(range(65, 75)),
        '75-84': list(range(75, 85)),
        '85-89': list(range(85, 90))
    }
    
    mape_by_group = {}
    for group_name, group_ages in age_groups.items():
        # 找到这些年龄在ages列表中的索引
        age_indices = [ages.index(age) for age in group_ages]
        true_group = ln_mx_test[:, age_indices]
        pred_group = ln_mx_test_pred[:, age_indices]
        mape_by_group[group_name] = calculate_mape(true_group, pred_group)
    
    print(f"  测试期整体MAPE（对数尺度）: {mape_overall:.2f}%")
    for group_name, mape in mape_by_group.items():
        print(f"  {group_name}岁MAPE: {mape:.2f}%")
    
    # 6. 保存结果
    print("\n6. 保存结果...")
    os.makedirs('results', exist_ok=True)
    
    # 保存参数表格
    params_df = pd.DataFrame({
        'age': ages,
        'a_x': a_x,
        'b_x': b_x
    })
    params_df.to_csv('results/Table2.1_LeeCarter_params.csv', index=False)
    print(f"  参数表保存至: results/Table2.1_LeeCarter_params.csv")
    
    # 保存预测死亡率
    forecast_df.to_csv('results/lee_carter_forecast_mortality.csv')
    
    # 保存k_t序列（历史+预测）
    k_t_history_df = pd.DataFrame({
        'year': train_years,
        'k_t': k_t
    })
    k_t_forecast_df = pd.DataFrame({
        'year': forecast_years,
        'k_t': k_t_forecast
    })
    k_t_combined = pd.concat([k_t_history_df, k_t_forecast_df])
    k_t_combined.to_csv('results/lee_carter_k_t_series.csv', index=False)
    
    # 保存测试期评估结果
    eval_results = {
        'theta': theta,
        'sigma': sigma,
        'mape_overall': mape_overall,
        'mape_by_group': mape_by_group,
        'k_t_test': k_t_test.tolist(),
        'test_years': test_years
    }
    
    with open('results/lee_carter_evaluation.pkl', 'wb') as f:
        pickle.dump(eval_results, f)
    
    # 7. 生成图表
    print("\n7. 生成图表...")
    plt.figure(figsize=(12, 8))
    
    # 子图1: k_t历史走势及预测
    plt.subplot(2, 2, 1)
    plt.plot(train_years, k_t, 'b-o', label='历史k_t (1996-2018)', linewidth=2)
    plt.plot(forecast_years, k_t_forecast, 'r--', label='预测k_t (2024-2053)', linewidth=2)
    plt.axvline(x=2023, color='gray', linestyle=':', alpha=0.7, label='预测起点')
    plt.xlabel('年份')
    plt.ylabel('k_t')
    plt.title('Lee-Carter模型: k_t历史走势及预测')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # 子图2: a_x参数
    plt.subplot(2, 2, 2)
    plt.plot(ages, a_x, 'g-s', linewidth=2)
    plt.xlabel('年龄')
    plt.ylabel('a_x')
    plt.title('Lee-Carter参数: a_x (年龄别基准死亡率)')
    plt.grid(True, alpha=0.3)
    
    # 子图3: b_x参数
    plt.subplot(2, 2, 3)
    plt.plot(ages, b_x, 'm-^', linewidth=2)
    plt.xlabel('年龄')
    plt.ylabel('b_x')
    plt.title('Lee-Carter参数: b_x (年龄别敏感度)')
    plt.grid(True, alpha=0.3)
    
    # 子图4: 测试期预测误差（按年龄）
    plt.subplot(2, 2, 4)
    # 计算每个年龄的MAPE
    age_mape = []
    for age_idx, age in enumerate(ages):
        true_age = ln_mx_test[:, age_idx]
        pred_age = ln_mx_test_pred[:, age_idx]
        age_mape.append(calculate_mape(true_age, pred_age))
    
    plt.bar(ages, age_mape, alpha=0.7)
    plt.xlabel('年龄')
    plt.ylabel('MAPE (%)')
    plt.title('测试期各年龄预测误差 (2019-2023)')
    plt.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    plt.savefig('results/Fig2.1_k_t_forecast.png', dpi=300, bbox_inches='tight')
    print(f"  图表保存至: results/Fig2.1_k_t_forecast.png")
    
    # 保存Lee-Carter结果供后续使用
    lee_carter_results = {
        'a_x': a_x,
        'b_x': b_x,
        'k_t': k_t,
        'k_t_forecast': k_t_forecast,
        'theta': theta,
        'sigma': sigma,
        'mx_forecast': mx_forecast,
        'forecast_years': forecast_years,
        'mape_overall': mape_overall,
        'mape_by_group': mape_by_group,
        'ln_mx_test_pred': ln_mx_test_pred,
        'mx_test_pred': mx_test_pred
    }
    
    with open('results/lee_carter_results.pkl', 'wb') as f:
        pickle.dump(lee_carter_results, f)
    
    print("\n=== Lee-Carter模型分析完成 ===")
    return lee_carter_results

if __name__ == '__main__':
    results = lee_carter_analysis()