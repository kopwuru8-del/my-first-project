"""
长寿债券定价（蒙特卡洛模拟）
Step 6: 债券定价、风险溢价、VaR/CVaR计算
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import pickle
import os
from scipy.stats import norm

# 设置随机种子
np.random.seed(42)

def calculate_bond_prices():
    """计算长寿债券价格"""
    print("=== 长寿债券定价开始 ===")
    
    # 加载所需数据
    with open('results/survival_index_results.pkl', 'rb') as f:
        si_results = pickle.load(f)
    
    with open('results/lstm_full_results.pkl', 'rb') as f:
        lstm_results = pickle.load(f)
    
    with open('results/cir_results.pkl', 'rb') as f:
        cir_results = pickle.load(f)
    
    with open('results/preprocessed_data.pkl', 'rb') as f:
        data = pickle.load(f)
    
    # 提取数据
    forecast_years = si_results['forecast_years']
    survival_index = si_results['survival_index']  # LSTM预测的生存指数
    lc_survival_index = si_results['lc_survival_index']  # Lee-Carter基准生存指数
    discount_factors = cir_results['discount_factors']
    n_paths = discount_factors.shape[0]
    n_years = len(forecast_years)
    
    print(f"预测年份: {forecast_years[0]}-{forecast_years[-1]}")
    print(f"模拟路径数: {n_paths}")
    print(f"贴现因子形状: {discount_factors.shape}")
    print(f"生存指数形状: {survival_index.shape}")
    
    # 1. 债券设计参数
    print("\n1. 债券设计参数...")
    nominal_principal = 100.0  # 名义本金100元
    # 连续支付结构：每年支付金额 = 名义本金 × (基准生存指数下降值)
    # 基准生存指数使用Lee-Carter预测值
    
    # 2. 计算基准现金流
    print("2. 计算基准现金流...")
    # 基准生存指数的年下降值
    lc_si_decline = np.zeros(n_years)
    lc_si_decline[0] = 1.0 - lc_survival_index[0]  # 第一年下降
    for t in range(1, n_years):
        lc_si_decline[t] = lc_survival_index[t-1] - lc_survival_index[t]
    
    # 基准年度赔付现金流
    benchmark_cashflows = nominal_principal * lc_si_decline
    print(f"  基准现金流范围: [{benchmark_cashflows.min():.4f}, {benchmark_cashflows.max():.4f}]")
    print(f"  基准现金流总和: {benchmark_cashflows.sum():.4f}")
    
    # 3. 死亡率残差扰动
    print("\n3. 生成死亡率随机路径...")
    # 使用LSTM训练残差标准差（简化：使用测试期残差）
    lstm_residuals = lstm_results['y_test_original'] - lstm_results['y_pred_original']
    residual_std = np.std(lstm_residuals) * 0.8  # 乘以0.8作为扰动强度
    
    # 生成10,000条死亡率随机路径
    n_random_paths = 10000
    random_shocks = np.random.normal(0, residual_std, (n_random_paths, n_years))
    
    # 4. 计算每条路径的实际生存指数
    print("4. 计算每条路径的实际生存指数...")
    # 使用LSTM预测的生存指数作为基础，添加随机扰动
    actual_si_paths = np.zeros((n_random_paths, n_years))
    
    for i in range(n_random_paths):
        # 对生存指数添加累积扰动
        perturbed_si = survival_index.copy()
        for t in range(n_years):
            # 扰动影响：随机冲击影响生存指数下降速度
            shock_effect = np.exp(random_shocks[i, t] * 0.1)  # 缩放因子
            if t == 0:
                perturbed_si[t] = perturbed_si[t] * shock_effect
            else:
                # 保持下降趋势的一致性
                prev_decline = survival_index[t-1] - survival_index[t]
                perturbed_decline = prev_decline * shock_effect
                perturbed_si[t] = perturbed_si[t-1] - perturbed_decline
        
        # 确保生存指数在合理范围内
        perturbed_si = np.clip(perturbed_si, 0.01, 1.0)
        actual_si_paths[i] = perturbed_si
    
    print(f"  实际生存指数路径形状: {actual_si_paths.shape}")
    print(f"  实际生存指数范围: [{actual_si_paths.min():.4f}, {actual_si_paths.max():.4f}]")
    
    # 5. 计算每条路径的实际现金流
    print("\n5. 计算每条路径的实际现金流...")
    actual_cashflow_paths = np.zeros((n_random_paths, n_years))
    
    for i in range(n_random_paths):
        si_path = actual_si_paths[i]
        # 计算年下降值
        si_decline_path = np.zeros(n_years)
        si_decline_path[0] = 1.0 - si_path[0]
        for t in range(1, n_years):
            si_decline_path[t] = si_path[t-1] - si_path[t]
        
        actual_cashflow_paths[i] = nominal_principal * si_decline_path
    
    print(f"  实际现金流路径形状: {actual_cashflow_paths.shape}")
    print(f"  实际现金流范围: [{actual_cashflow_paths.min():.4f}, {actual_cashflow_paths.max():.4f}]")
    
    # 6. 蒙特卡洛模拟债券价格
    print("\n6. 蒙特卡洛模拟债券价格...")
    # 使用CIR模拟的贴现因子（需要匹配路径数）
    # 简化：使用贴现因子的均值路径
    mean_discount = discount_factors.mean(axis=0)
    
    bond_prices = np.zeros(n_random_paths)
    
    for i in range(n_random_paths):
        # 计算现值
        pv = 0.0
        for t in range(n_years):
            pv += actual_cashflow_paths[i, t] * mean_discount[t]
        bond_prices[i] = pv
    
    print(f"  债券价格形状: {bond_prices.shape}")
    print(f"  债券价格范围: [{bond_prices.min():.4f}, {bond_prices.max():.4f}]")
    
    # 7. 计算关键统计量
    print("\n7. 计算关键统计量...")
    bond_price_mean = np.mean(bond_prices)
    bond_price_std = np.std(bond_prices)
    bond_price_median = np.median(bond_prices)
    
    # 长寿风险溢价 = 债券价格均值 - 无风险债券价格
    # 无风险债券价格 = 名义本金 × 30年贴现因子（零息债券）
    risk_free_price = nominal_principal * mean_discount[-1]  # 30年贴现因子
    longevity_risk_premium = bond_price_mean - risk_free_price
    longevity_risk_premium_pct = (longevity_risk_premium / risk_free_price) * 100
    
    # 价格波动率
    price_volatility = bond_price_std / bond_price_mean * 100
    
    # VaR(95%)和CVaR(95%)
    sorted_prices = np.sort(bond_prices)
    var_95 = np.percentile(bond_prices, 5)  # 5%分位数（左尾）
    cvar_95 = sorted_prices[sorted_prices <= var_95].mean()
    
    print(f"  债券理论价格（均值）: {bond_price_mean:.4f}")
    print(f"  债券价格中位数: {bond_price_median:.4f}")
    print(f"  债券价格标准差: {bond_price_std:.4f}")
    print(f"  无风险债券价格: {risk_free_price:.4f}")
    print(f"  长寿风险溢价: {longevity_risk_premium:.4f} ({longevity_risk_premium_pct:.2f}%)")
    print(f"  价格波动率: {price_volatility:.2f}%")
    print(f"  VaR(95%): {var_95:.4f}")
    print(f"  CVaR(95%): {cvar_95:.4f}")
    
    # 8. 保存结果
    print("\n8. 保存结果...")
    os.makedirs('results', exist_ok=True)
    
    # 保存债券价格分布
    bond_price_df = pd.DataFrame({
        'bond_price': bond_prices
    })
    bond_price_df.to_csv('results/bond_price_distribution.csv', index=False)
    
    # 保存关键统计量
    stats_df = pd.DataFrame({
        '统计量': ['理论价格', '中位数', '标准差', '无风险价格', '风险溢价', '风险溢价%', '价格波动率%', 'VaR(95%)', 'CVaR(95%)'],
        '值': [bond_price_mean, bond_price_median, bond_price_std, risk_free_price, 
               longevity_risk_premium, longevity_risk_premium_pct, price_volatility, var_95, cvar_95]
    })
    stats_df.to_csv('results/Table6.1_Bond_pricing_stats.csv', index=False)
    print(f"  统计量表保存至: results/Table6.1_Bond_pricing_stats.csv")
    
    # 保存现金流数据
    cashflow_df = pd.DataFrame({
        'year': forecast_years,
        'benchmark_cashflow': benchmark_cashflows,
        'mean_actual_cashflow': actual_cashflow_paths.mean(axis=0)
    })
    cashflow_df.to_csv('results/bond_cashflows.csv', index=False)
    
    # 保存完整结果供后续使用
    bond_results = {
        'bond_prices': bond_prices,
        'bond_price_mean': bond_price_mean,
        'bond_price_std': bond_price_std,
        'longevity_risk_premium': longevity_risk_premium,
        'longevity_risk_premium_pct': longevity_risk_premium_pct,
        'price_volatility': price_volatility,
        'var_95': var_95,
        'cvar_95': cvar_95,
        'forecast_years': forecast_years,
        'benchmark_cashflows': benchmark_cashflows,
        'actual_cashflow_paths': actual_cashflow_paths,
        'actual_si_paths': actual_si_paths,
        'mean_discount': mean_discount
    }
    
    with open('results/bond_pricing_results.pkl', 'wb') as f:
        pickle.dump(bond_results, f)
    
    # 9. 生成图表
    print("\n9. 生成图表...")
    plt.figure(figsize=(14, 10))
    
    # 子图1: 债券价格分布直方图
    plt.subplot(2, 3, 1)
    plt.hist(bond_prices, bins=50, alpha=0.7, edgecolor='black', color='blue')
    plt.axvline(x=bond_price_mean, color='r', linestyle='--', linewidth=2, label=f'理论价格={bond_price_mean:.2f}')
    plt.axvline(x=var_95, color='orange', linestyle=':', linewidth=2, label=f'VaR(95%)={var_95:.2f}')
    plt.axvline(x=risk_free_price, color='green', linestyle='-.', linewidth=2, label=f'无风险价格={risk_free_price:.2f}')
    plt.xlabel('债券价格')
    plt.ylabel('频数')
    plt.title('长寿债券价格分布 (蒙特卡洛模拟)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # 子图2: 生存指数路径对比
    plt.subplot(2, 3, 2)
    # 绘制几条样本路径
    for i in range(min(10, n_random_paths)):
        plt.plot(forecast_years, actual_si_paths[i], alpha=0.2, color='blue')
    
    plt.plot(forecast_years, survival_index, 'r-', linewidth=3, label='LSTM预测均值')
    plt.plot(forecast_years, lc_survival_index, 'g--', linewidth=2, label='Lee-Carter基准')
    plt.xlabel('年份')
    plt.ylabel('生存指数')
    plt.title('生存指数路径对比')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # 子图3: 现金流对比
    plt.subplot(2, 3, 3)
    plt.plot(forecast_years, benchmark_cashflows, 'g-', linewidth=2, label='基准现金流')
    plt.plot(forecast_years, actual_cashflow_paths.mean(axis=0), 'b-', linewidth=2, label='实际现金流均值')
    plt.fill_between(forecast_years, 
                     actual_cashflow_paths.mean(axis=0) - actual_cashflow_paths.std(axis=0),
                     actual_cashflow_paths.mean(axis=0) + actual_cashflow_paths.std(axis=0),
                     alpha=0.2, color='blue', label='±1标准差')
    plt.xlabel('年份')
    plt.ylabel('现金流')
    plt.title('债券年度现金流对比')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # 子图4: 贴现因子路径
    plt.subplot(2, 3, 4)
    # 绘制几条贴现因子样本路径
    for i in range(min(10, discount_factors.shape[0])):
        plt.plot(forecast_years, discount_factors[i], alpha=0.1, color='green')
    
    plt.plot(forecast_years, mean_discount, 'r-', linewidth=3, label='均值路径')
    plt.xlabel('年份')
    plt.ylabel('贴现因子')
    plt.title('CIR贴现因子路径')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # 子图5: 债券价格累积分布函数
    plt.subplot(2, 3, 5)
    sorted_prices = np.sort(bond_prices)
    cdf = np.arange(1, len(sorted_prices) + 1) / len(sorted_prices)
    plt.plot(sorted_prices, cdf, 'b-', linewidth=2)
    plt.axvline(x=var_95, color='orange', linestyle=':', linewidth=2, label=f'VaR(95%)={var_95:.2f}')
    plt.axvline(x=cvar_95, color='red', linestyle='--', linewidth=2, label=f'CVaR(95%)={cvar_95:.2f}')
    plt.xlabel('债券价格')
    plt.ylabel('累积概率')
    plt.title('债券价格累积分布函数')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # 子图6: 风险指标对比
    plt.subplot(2, 3, 6)
    risk_metrics = ['理论价格', '无风险价格', '风险溢价', 'VaR(95%)']
    risk_values = [bond_price_mean, risk_free_price, longevity_risk_premium, var_95]
    
    bars = plt.bar(risk_metrics, risk_values, alpha=0.7, color=['blue', 'green', 'orange', 'red'])
    plt.ylabel('价格/溢价')
    plt.title('长寿债券风险指标')
    plt.xticks(rotation=45)
    plt.grid(True, alpha=0.3, axis='y')
    
    # 在柱状图上添加数值标签
    for bar, value in zip(bars, risk_values):
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., height + 0.5,
                 f'{value:.2f}', ha='center', va='bottom')
    
    plt.tight_layout()
    plt.savefig('results/Fig6.1_Bond_price_distribution.png', dpi=300, bbox_inches='tight')
    print(f"  图表保存至: results/Fig6.1_Bond_price_distribution.png")
    
    # 额外图表: 债券价格与生存指数的关系
    fig, ax1 = plt.subplots(figsize=(10, 6))
    
    color = 'tab:blue'
    ax1.set_xlabel('年份')
    ax1.set_ylabel('生存指数', color=color)
    ax1.plot(forecast_years, survival_index, color=color, linewidth=2, label='LSTM预测')
    ax1.plot(forecast_years, lc_survival_index, color='green', linestyle='--', linewidth=2, label='Lee-Carter基准')
    ax1.tick_params(axis='y', labelcolor=color)
    
    ax2 = ax1.twinx()
    color = 'tab:red'
    ax2.set_ylabel('贴现因子', color=color)
    ax2.plot(forecast_years, mean_discount, color=color, linewidth=2, label='贴现因子')
    ax2.tick_params(axis='y', labelcolor=color)
    
    plt.title('生存指数与贴现因子时间序列')
    fig.tight_layout()
    plt.savefig('results/survival_discount_timeseries.png', dpi=300, bbox_inches='tight')
    print(f"  额外图表保存至: results/survival_discount_timeseries.png")
    
    print("\n=== 长寿债券定价完成 ===")
    return bond_results

if __name__ == '__main__':
    results = calculate_bond_prices()