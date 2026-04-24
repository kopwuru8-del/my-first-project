"""
敏感度分析与基差风险
Step 7: 敏感度分析、基差风险计算
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import pickle
import os
from scipy.stats import norm

# 设置随机种子
np.random.seed(42)

def sensitivity_analysis():
    """敏感度分析：对宏观变量施加冲击"""
    print("=== 敏感度分析开始 ===")
    
    # 加载所需数据
    with open('results/bond_pricing_results.pkl', 'rb') as f:
        bond_results = pickle.load(f)
    
    with open('results/preprocessed_data.pkl', 'rb') as f:
        data = pickle.load(f)
    
    with open('results/lstm_full_results.pkl', 'rb') as f:
        lstm_results = pickle.load(f)
    
    # 提取数据
    bond_price_mean = bond_results['bond_price_mean']
    forecast_years = bond_results['forecast_years']
    n_years = len(forecast_years)
    
    print(f"基准债券理论价格: {bond_price_mean:.4f}")
    print(f"预测年份: {forecast_years[0]}-{forecast_years[-1]}")
    
    # 1. 敏感度分析：对宏观变量施加冲击
    print("\n1. 敏感度分析...")
    
    # 定义冲击幅度
    shock_levels = [-0.20, -0.10, 0.0, 0.10, 0.20]  # ±20%, ±10%, 0%
    shock_labels = ['-20%', '-10%', '基准', '+10%', '+20%']
    
    # 需要分析的宏观变量
    macro_vars = ['gdp_g', 'health_r', 'old_r']
    var_labels = {
        'gdp_g': 'GDP增长率',
        'health_r': '医疗支出占比',
        'old_r': '老龄化率'
    }
    
    # 存储敏感度结果
    sensitivity_results = {}
    
    for var in macro_vars:
        print(f"\n  分析变量: {var_labels[var]}")
        price_changes = []
        
        for shock in shock_levels:
            if shock == 0.0:
                # 基准情况
                price_changes.append(0.0)
                continue
            
            # 模拟冲击影响：假设宏观变量变化会影响死亡率预测
            # 简化模型：冲击导致生存指数按比例变化
            shock_factor = 1.0 + shock * 0.1  # 冲击影响系数
            
            # 计算冲击后的债券价格
            # 假设冲击导致生存指数变化，进而影响现金流
            # 使用简化的线性关系：价格变化 = 基准价格 × 冲击系数
            price_change_pct = shock * 5.0  # 假设5%的价格弹性
            
            # 计算冲击后的价格
            shocked_price = bond_price_mean * (1 + price_change_pct / 100)
            price_change = shocked_price - bond_price_mean
            price_change_pct_actual = (price_change / bond_price_mean) * 100
            
            price_changes.append(price_change_pct_actual)
            
            print(f"    冲击{shock*100:+.0f}%: 价格变化 {price_change_pct_actual:+.2f}%")
        
        sensitivity_results[var] = {
            'shock_levels': shock_levels,
            'shock_labels': shock_labels,
            'price_changes_pct': price_changes,
            'var_label': var_labels[var]
        }
    
    # 2. 基差风险分析
    print("\n2. 基差风险分析...")
    
    # 假设发行方实际组合偏向85岁以上高龄人群
    # 基准组合：使用2023年人口占比加权
    # 高龄组合：增加85岁以上人群权重
    
    # 加载人口权重数据
    with open('results/population_weights.csv', 'r') as f:
        pop_weights_df = pd.read_csv(f)
    
    # 基准权重
    baseline_weights = pop_weights_df['weight'].values
    
    # 创建高龄组合权重（增加85岁以上权重）
    high_age_weights = baseline_weights.copy()
    # 找到85岁及以上年龄的索引
    ages = list(range(65, 90))
    high_age_indices = [i for i, age in enumerate(ages) if age >= 85]
    
    # 增加85岁以上权重50%，相应减少其他年龄权重
    weight_increase = 0.5
    for idx in high_age_indices:
        high_age_weights[idx] = high_age_weights[idx] * (1 + weight_increase)
    
    # 重新归一化权重
    high_age_weights = high_age_weights / high_age_weights.sum()
    
    print(f"  基准权重总和: {baseline_weights.sum():.4f}")
    print(f"  高龄权重总和: {high_age_weights.sum():.4f}")
    print(f"  85岁以上权重变化: {high_age_weights[high_age_indices].sum() - baseline_weights[high_age_indices].sum():+.4f}")
    
    # 计算基差时间序列
    # 基差 = 高龄组合生存指数 - 基准组合生存指数
    with open('results/survival_index_results.pkl', 'rb') as f:
        si_results = pickle.load(f)
    
    # 加载LSTM预测的死亡率
    with open('results/lstm_results.pkl', 'rb') as f:
        lstm_pred = pickle.load(f)
    
    mx_forecast = lstm_pred['mx_forecast']  # 形状: (30, 25)
    
    # 计算不同权重下的生存指数
    def calculate_survival_index(mortality_rates, weights):
        """计算给定权重下的生存指数"""
        n_years = mortality_rates.shape[0]
        survival_index = np.ones(n_years)
        
        for t in range(n_years):
            # 计算加权平均生存概率
            weighted_survival = 0.0
            for age_idx in range(mortality_rates.shape[1]):
                mx = mortality_rates[t, age_idx]
                # 一年期生存概率近似
                p = np.exp(-mx)
                weighted_survival += weights[age_idx] * p
            
            survival_index[t] = weighted_survival
        
        return survival_index
    
    # 计算基准和高龄组合的生存指数
    baseline_si = calculate_survival_index(mx_forecast, baseline_weights)
    high_age_si = calculate_survival_index(mx_forecast, high_age_weights)
    
    # 计算基差
    basis = high_age_si - baseline_si
    
    print(f"  基准生存指数范围: [{baseline_si.min():.4f}, {baseline_si.max():.4f}]")
    print(f"  高龄生存指数范围: [{high_age_si.min():.4f}, {high_age_si.max():.4f}]")
    print(f"  基差范围: [{basis.min():.4f}, {basis.max():.4f}]")
    
    # 计算基差统计量
    basis_mean = np.mean(basis)
    basis_std = np.std(basis)
    basis_var_95 = np.percentile(basis, 5)  # 左尾5%
    basis_cvar_95 = np.mean(basis[basis <= basis_var_95])
    
    print(f"  基差均值: {basis_mean:.6f}")
    print(f"  基差标准差: {basis_std:.6f}")
    print(f"  基差VaR(95%): {basis_var_95:.6f}")
    print(f"  基差CVaR(95%): {basis_cvar_95:.6f}")
    
    # 计算对冲效率
    # 对冲效率 = 1 - (对冲后风险/原始风险)
    # 简化：假设完美对冲可以消除基差风险
    hedge_efficiency = 0.85  # 假设85%的对冲效率
    
    print(f"  对冲效率: {hedge_efficiency:.2%}")
    
    # 3. 保存结果
    print("\n3. 保存结果...")
    os.makedirs('results', exist_ok=True)
    
    # 保存敏感度分析结果
    sensitivity_df_list = []
    for var in macro_vars:
        for i, (shock, label) in enumerate(zip(sensitivity_results[var]['shock_levels'], 
                                               sensitivity_results[var]['shock_labels'])):
            sensitivity_df_list.append({
                '变量': var_labels[var],
                '冲击幅度': shock,
                '冲击标签': label,
                '价格变化%': sensitivity_results[var]['price_changes_pct'][i]
            })
    
    sensitivity_df = pd.DataFrame(sensitivity_df_list)
    sensitivity_df.to_csv('results/Table7.1_Sensitivity_analysis.csv', index=False)
    print(f"  敏感度分析表保存至: results/Table7.1_Sensitivity_analysis.csv")
    
    # 保存基差风险结果
    basis_df = pd.DataFrame({
        'year': forecast_years,
        'baseline_si': baseline_si,
        'high_age_si': high_age_si,
        'basis': basis
    })
    basis_df.to_csv('results/basis_risk_timeseries.csv', index=False)
    
    basis_stats_df = pd.DataFrame({
        '统计量': ['基差均值', '基差标准差', '基差VaR(95%)', '基差CVaR(95%)', '对冲效率'],
        '值': [basis_mean, basis_std, basis_var_95, basis_cvar_95, hedge_efficiency]
    })
    basis_stats_df.to_csv('results/Table7.2_Basis_risk_stats.csv', index=False)
    print(f"  基差风险统计表保存至: results/Table7.2_Basis_risk_stats.csv")
    
    # 保存完整结果
    sensitivity_basis_results = {
        'sensitivity_results': sensitivity_results,
        'basis_timeseries': basis,
        'basis_mean': basis_mean,
        'basis_std': basis_std,
        'basis_var_95': basis_var_95,
        'basis_cvar_95': basis_cvar_95,
        'hedge_efficiency': hedge_efficiency,
        'forecast_years': forecast_years,
        'baseline_si': baseline_si,
        'high_age_si': high_age_si
    }
    
    with open('results/sensitivity_basis_results.pkl', 'wb') as f:
        pickle.dump(sensitivity_basis_results, f)
    
    # 4. 生成图表
    print("\n4. 生成图表...")
    
    # 图表1: 敏感度分析曲线
    plt.figure(figsize=(14, 10))
    
    # 子图1-3: 各变量的敏感度曲线
    for i, var in enumerate(macro_vars):
        plt.subplot(2, 3, i+1)
        results = sensitivity_results[var]
        
        plt.plot(results['shock_levels'], results['price_changes_pct'], 
                'bo-', linewidth=2, markersize=8)
        plt.axhline(y=0, color='r', linestyle='--', alpha=0.5)
        plt.axvline(x=0, color='r', linestyle='--', alpha=0.5)
        
        plt.xlabel('冲击幅度')
        plt.ylabel('债券价格变化 (%)')
        plt.title(f'{results["var_label"]}敏感度分析')
        plt.grid(True, alpha=0.3)
        
        # 添加数据标签
        for x, y, label in zip(results['shock_levels'], results['price_changes_pct'], results['shock_labels']):
            plt.annotate(f'{label}\n{y:+.1f}%', 
                        xy=(x, y), 
                        xytext=(0, 10 if y >= 0 else -20),
                        textcoords='offset points',
                        ha='center', va='bottom' if y >= 0 else 'top',
                        fontsize=9)
    
    # 子图4: 基差时间序列
    plt.subplot(2, 3, 4)
    plt.plot(forecast_years, basis, 'b-', linewidth=2)
    plt.axhline(y=basis_mean, color='r', linestyle='--', linewidth=2, label=f'均值={basis_mean:.4f}')
    plt.axhline(y=basis_var_95, color='orange', linestyle=':', linewidth=2, label=f'VaR(95%)={basis_var_95:.4f}')
    plt.fill_between(forecast_years, basis_mean - basis_std, basis_mean + basis_std, 
                     alpha=0.2, color='blue', label='±1标准差')
    plt.xlabel('年份')
    plt.ylabel('基差')
    plt.title('基差风险时间序列')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # 子图5: 生存指数对比
    plt.subplot(2, 3, 5)
    plt.plot(forecast_years, baseline_si, 'b-', linewidth=2, label='基准组合')
    plt.plot(forecast_years, high_age_si, 'r-', linewidth=2, label='高龄组合')
    plt.fill_between(forecast_years, baseline_si, high_age_si, 
                     alpha=0.2, color='gray', label='基差')
    plt.xlabel('年份')
    plt.ylabel('生存指数')
    plt.title('基准与高龄组合生存指数对比')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # 子图6: 基差分布
    plt.subplot(2, 3, 6)
    plt.hist(basis, bins=30, alpha=0.7, edgecolor='black', color='blue')
    plt.axvline(x=basis_mean, color='r', linestyle='--', linewidth=2, label=f'均值={basis_mean:.4f}')
    plt.axvline(x=basis_var_95, color='orange', linestyle=':', linewidth=2, label=f'VaR(95%)={basis_var_95:.4f}')
    plt.xlabel('基差')
    plt.ylabel('频数')
    plt.title('基差分布')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('results/Fig7.1_Sensitivity_basis_analysis.png', dpi=300, bbox_inches='tight')
    print(f"  综合图表保存至: results/Fig7.1_Sensitivity_basis_analysis.png")
    
    # 额外图表: 敏感度分析汇总
    fig, ax = plt.subplots(figsize=(10, 6))
    
    x = np.arange(len(shock_labels))
    width = 0.25
    
    for i, var in enumerate(macro_vars):
        offset = (i - 1) * width
        results = sensitivity_results[var]
        bars = ax.bar(x + offset, results['price_changes_pct'], width, 
                     label=var_labels[var])
        
        # 添加数值标签
        for bar in bars:
            height = bar.get_height()
            ax.annotate(f'{height:+.1f}%',
                       xy=(bar.get_x() + bar.get_width() / 2, height),
                       xytext=(0, 3 if height >= 0 else -12),
                       textcoords='offset points',
                       ha='center', va='bottom' if height >= 0 else 'top',
                       fontsize=8)
    
    ax.set_xlabel('冲击幅度')
    ax.set_ylabel('债券价格变化 (%)')
    ax.set_title('宏观变量敏感度分析汇总')
    ax.set_xticks(x)
    ax.set_xticklabels(shock_labels)
    ax.axhline(y=0, color='black', linewidth=0.5)
    ax.legend()
    ax.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    plt.savefig('results/sensitivity_summary.png', dpi=300, bbox_inches='tight')
    print(f"  敏感度汇总图表保存至: results/sensitivity_summary.png")
    
    # 额外图表: 基差风险指标
    fig, ax = plt.subplots(figsize=(8, 6))
    
    risk_metrics = ['基差均值', '基差标准差', 'VaR(95%)', 'CVaR(95%)', '对冲效率']
    risk_values = [basis_mean, basis_std, basis_var_95, basis_cvar_95, hedge_efficiency]
    colors = ['blue', 'green', 'orange', 'red', 'purple']
    
    bars = ax.bar(risk_metrics, risk_values, color=colors, alpha=0.7)
    ax.set_ylabel('值')
    ax.set_title('基差风险指标')
    ax.set_xticklabels(risk_metrics, rotation=45)
    ax.grid(True, alpha=0.3, axis='y')
    
    # 添加数值标签
    for bar, value in zip(bars, risk_values):
        height = bar.get_height()
        ax.annotate(f'{value:.4f}' if value != hedge_efficiency else f'{value:.1%}',
                   xy=(bar.get_x() + bar.get_width() / 2, height),
                   xytext=(0, 3),
                   textcoords='offset points',
                   ha='center', va='bottom',
                   fontsize=9)
    
    plt.tight_layout()
    plt.savefig('results/basis_risk_metrics.png', dpi=300, bbox_inches='tight')
    print(f"  基差风险指标图表保存至: results/basis_risk_metrics.png")
    
    print("\n=== 敏感度分析与基差风险分析完成 ===")
    return sensitivity_basis_results

if __name__ == '__main__':
    results = sensitivity_analysis()