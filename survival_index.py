"""
群体加权生存指数构建
Step 4: 基于LSTM预测的死亡率计算生存指数
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import pickle
import os

# 设置随机种子
np.random.seed(42)

def calculate_survival_index():
    """计算群体加权生存指数"""
    print("=== 群体加权生存指数构建开始 ===")
    
    # 加载预处理数据
    with open('results/preprocessed_data.pkl', 'rb') as f:
        data = pickle.load(f)
    
    # 加载LSTM预测结果
    try:
        with open('results/lstm_results.pkl', 'rb') as f:
            lstm_results = pickle.load(f)
        mx_forecast = lstm_results['mx_forecast']
        forecast_years = lstm_results['forecast_years']
        print(f"加载LSTM预测结果: {len(forecast_years)}年预测")
    except FileNotFoundError:
        print("警告: LSTM预测结果未找到，使用Lee-Carter预测作为替代")
        # 使用Lee-Carter预测
        with open('results/lee_carter_results.pkl', 'rb') as f:
            lc_results = pickle.load(f)
        mx_forecast = lc_results['mx_forecast']
        forecast_years = lc_results['forecast_years']
        print(f"使用Lee-Carter预测: {len(forecast_years)}年预测")
    
    ages = data['ages']
    pop_df = data['pop_df']  # 人口权重
    
    print(f"年龄范围: {min(ages)}-{max(ages)}岁")
    print(f"预测年份: {forecast_years[0]}-{forecast_years[-1]}")
    print(f"死亡率预测形状: {mx_forecast.shape}")
    
    # 1. 计算一年期生存概率
    print("\n1. 计算一年期生存概率...")
    # 使用指数近似: p_x(t) = exp(-mx(t))
    survival_prob = np.exp(-mx_forecast)
    
    # 检查生存概率范围
    print(f"  生存概率范围: [{survival_prob.min():.6f}, {survival_prob.max():.6f}]")
    
    # 2. 计算累计生存概率
    print("\n2. 计算累计生存概率...")
    n_years = len(forecast_years)
    n_ages = len(ages)
    
    cumulative_survival = np.zeros((n_years, n_ages))
    
    for age_idx in range(n_ages):
        cum_prod = 1.0
        for year_idx in range(n_years):
            cum_prod *= survival_prob[year_idx, age_idx]
            cumulative_survival[year_idx, age_idx] = cum_prod
    
    print(f"  累计生存概率范围: [{cumulative_survival.min():.6f}, {cumulative_survival.max():.6f}]")
    
    # 3. 计算群体加权生存指数
    print("\n3. 计算群体加权生存指数...")
    # 获取各年龄权重
    weights = np.array([pop_df.loc[age, 'weight'] for age in ages])
    
    # 计算加权生存指数
    survival_index = np.zeros(n_years)
    for year_idx in range(n_years):
        weighted_sum = 0.0
        for age_idx in range(n_ages):
            weighted_sum += cumulative_survival[year_idx, age_idx] * weights[age_idx]
        survival_index[year_idx] = weighted_sum
    
    print(f"  生存指数范围: [{survival_index.min():.6f}, {survival_index.max():.6f}]")
    print(f"  2024年生存指数: {survival_index[0]:.6f}")
    print(f"  2053年生存指数: {survival_index[-1]:.6f}")
    
    # 4. 计算Lee-Carter基准生存指数（用于债券定价）
    print("\n4. 计算Lee-Carter基准生存指数...")
    with open('results/lee_carter_results.pkl', 'rb') as f:
        lc_results = pickle.load(f)
    
    lc_mx_forecast = lc_results['mx_forecast']
    lc_survival_prob = np.exp(-lc_mx_forecast)
    
    lc_cumulative_survival = np.zeros((n_years, n_ages))
    for age_idx in range(n_ages):
        cum_prod = 1.0
        for year_idx in range(n_years):
            cum_prod *= lc_survival_prob[year_idx, age_idx]
            lc_cumulative_survival[year_idx, age_idx] = cum_prod
    
    lc_survival_index = np.zeros(n_years)
    for year_idx in range(n_years):
        weighted_sum = 0.0
        for age_idx in range(n_ages):
            weighted_sum += lc_cumulative_survival[year_idx, age_idx] * weights[age_idx]
        lc_survival_index[year_idx] = weighted_sum
    
    print(f"  Lee-Carter生存指数范围: [{lc_survival_index.min():.6f}, {lc_survival_index.max():.6f}]")
    
    # 5. 保存结果
    print("\n5. 保存结果...")
    os.makedirs('results', exist_ok=True)
    
    # 保存生存指数时间序列
    si_df = pd.DataFrame({
        'year': forecast_years,
        'SI_LSTM': survival_index,
        'SI_LeeCarter': lc_survival_index
    })
    si_df.to_csv('results/survival_index_series.csv', index=False)
    print(f"  生存指数时间序列保存至: results/survival_index_series.csv")
    
    # 保存详细数据
    detailed_df = pd.DataFrame(cumulative_survival, index=forecast_years, columns=ages)
    detailed_df.to_csv('results/cumulative_survival_probabilities.csv')
    
    # 保存权重
    weights_df = pd.DataFrame({
        'age': ages,
        'weight': weights
    })
    weights_df.to_csv('results/population_weights.csv', index=False)
    
    # 保存生存指数结果供后续使用
    si_results = {
        'forecast_years': forecast_years,
        'survival_index': survival_index,
        'lc_survival_index': lc_survival_index,
        'cumulative_survival': cumulative_survival,
        'lc_cumulative_survival': lc_cumulative_survival,
        'weights': weights,
        'ages': ages
    }
    
    with open('results/survival_index_results.pkl', 'wb') as f:
        pickle.dump(si_results, f)
    
    # 6. 生成图表
    print("\n6. 生成图表...")
    plt.figure(figsize=(12, 8))
    
    # 子图1: 群体加权生存指数时间序列
    plt.subplot(2, 2, 1)
    plt.plot(forecast_years, survival_index, 'b-', linewidth=2, label='LSTM预测')
    plt.plot(forecast_years, lc_survival_index, 'r--', linewidth=2, label='Lee-Carter预测')
    plt.xlabel('年份')
    plt.ylabel('群体加权生存指数 (SI)')
    plt.title('群体加权生存指数时间序列 (2024-2053)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # 子图2: 生存指数下降速度
    plt.subplot(2, 2, 2)
    # 计算年下降率
    si_decline = np.diff(survival_index) / survival_index[:-1] * 100
    lc_si_decline = np.diff(lc_survival_index) / lc_survival_index[:-1] * 100
    
    plt.plot(forecast_years[1:], si_decline, 'b-', linewidth=2, label='LSTM预测')
    plt.plot(forecast_years[1:], lc_si_decline, 'r--', linewidth=2, label='Lee-Carter预测')
    plt.xlabel('年份')
    plt.ylabel('年下降率 (%)')
    plt.title('生存指数年下降率')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # 子图3: 不同年龄累计生存概率（2053年）
    plt.subplot(2, 2, 3)
    age_labels = [f'{age}' for age in ages]
    plt.bar(age_labels[:10], cumulative_survival[-1, :10], alpha=0.7, label='LSTM预测')
    plt.bar(age_labels[:10], lc_cumulative_survival[-1, :10], alpha=0.7, label='Lee-Carter预测', width=0.4)
    plt.xlabel('年龄 (65-74岁)')
    plt.ylabel('2053年累计生存概率')
    plt.title('不同年龄累计生存概率对比 (2053年)')
    plt.xticks(rotation=45)
    plt.legend()
    plt.grid(True, alpha=0.3, axis='y')
    
    # 子图4: 生存指数差异
    plt.subplot(2, 2, 4)
    si_diff = survival_index - lc_survival_index
    plt.plot(forecast_years, si_diff, 'g-', linewidth=2)
    plt.axhline(y=0, color='gray', linestyle=':', alpha=0.7)
    plt.xlabel('年份')
    plt.ylabel('生存指数差异 (LSTM - Lee-Carter)')
    plt.title('LSTM与Lee-Carter预测差异')
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('results/Fig4.1_Survival_index.png', dpi=300, bbox_inches='tight')
    print(f"  图表保存至: results/Fig4.1_Survival_index.png")
    
    # 额外图表: 生存曲面图
    fig = plt.figure(figsize=(10, 6))
    ax = fig.add_subplot(111, projection='3d')
    
    # 创建网格
    X, Y = np.meshgrid(forecast_years, ages)
    Z = cumulative_survival.T  # 转置以匹配网格
    
    # 绘制曲面
    surf = ax.plot_surface(X, Y, Z, cmap='viridis', alpha=0.8)
    ax.set_xlabel('年份')
    ax.set_ylabel('年龄')
    ax.set_zlabel('累计生存概率')
    ax.set_title('累计生存概率曲面 (LSTM预测)')
    fig.colorbar(surf, shrink=0.5, aspect=5)
    
    plt.savefig('results/survival_surface_3d.png', dpi=300, bbox_inches='tight')
    print(f"  3D曲面图保存至: results/survival_surface_3d.png")
    
    # 7. 输出关键统计量
    print("\n7. 关键统计量:")
    print(f"  LSTM生存指数均值: {survival_index.mean():.6f}")
    print(f"  Lee-Carter生存指数均值: {lc_survival_index.mean():.6f}")
    print(f"  生存指数差异均值: {si_diff.mean():.6f}")
    print(f"  2053年生存指数: LSTM={survival_index[-1]:.6f}, Lee-Carter={lc_survival_index[-1]:.6f}")
    
    # 计算平均年下降率
    avg_decline_lstm = np.mean(si_decline)
    avg_decline_lc = np.mean(lc_si_decline)
    print(f"  平均年下降率: LSTM={avg_decline_lstm:.4f}%, Lee-Carter={avg_decline_lc:.4f}%")
    
    print("\n=== 群体加权生存指数构建完成 ===")
    return si_results

if __name__ == '__main__':
    results = calculate_survival_index()