"""
CIR随机利率模型
Step 5: 使用极大似然估计CIR参数，模拟利率路径
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import pickle
import os
from scipy.optimize import minimize
from scipy.stats import chi2

# 设置随机种子
np.random.seed(42)

def cir_mle_estimation(rates):
    """使用极大似然估计CIR参数"""
    print("使用极大似然估计CIR参数...")
    
    n = len(rates) - 1
    dt = 1.0  # 年频数据
    
    # 准备数据
    r_t = rates[:-1]
    r_t1 = rates[1:]
    
    # 定义负对数似然函数
    def neg_log_likelihood(params):
        kappa, theta, sigma = params
        
        # 确保参数为正
        if kappa <= 0 or theta <= 0 or sigma <= 0:
            return 1e10
        
        # CIR模型的转移密度
        c = (2 * kappa) / (sigma**2 * (1 - np.exp(-kappa * dt)))
        q = (2 * kappa * theta) / sigma**2 - 1
        u = c * r_t * np.exp(-kappa * dt)
        v = c * r_t1
        
        # 使用修正贝塞尔函数
        from scipy.special import iv  # 第一类修正贝塞尔函数
        
        # 计算对数似然
        log_lik = 0
        for i in range(n):
            try:
                bessel_term = iv(q, 2 * np.sqrt(u[i] * v[i]))
                if bessel_term <= 0:
                    log_lik += -1e10
                else:
                    log_lik += np.log(c) - u[i] - v[i] + 0.5 * q * np.log(v[i]/u[i]) + np.log(bessel_term)
            except:
                log_lik += -1e10
        
        return -log_lik
    
    # 初始参数猜测
    init_params = [0.5, np.mean(rates), 0.1]
    
    # 参数边界
    bounds = [(0.01, 5), (0.001, 0.2), (0.01, 0.5)]
    
    # 优化
    result = minimize(neg_log_likelihood, init_params, bounds=bounds, method='L-BFGS-B')
    
    if result.success:
        kappa_est, theta_est, sigma_est = result.x
        print(f"  优化成功!")
        print(f"  kappa (均值回复速度): {kappa_est:.6f}")
        print(f"  theta (长期均值): {theta_est:.6f}")
        print(f"  sigma (波动率): {sigma_est:.6f}")
        print(f"  负对数似然值: {result.fun:.6f}")
    else:
        print(f"  优化失败，使用矩估计")
        # 使用矩估计作为备选
        kappa_est, theta_est, sigma_est = cir_moment_estimation(rates)
    
    return kappa_est, theta_est, sigma_est

def cir_moment_estimation(rates):
    """使用矩估计法估计CIR参数（更稳定）"""
    print("使用矩估计法估计CIR参数...")
    
    n = len(rates) - 1
    dt = 1.0
    
    # 计算样本矩
    r_mean = np.mean(rates)
    r_var = np.var(rates)
    
    # 一阶自相关系数
    if n > 1:
        autocorr = np.corrcoef(rates[:-1], rates[1:])[0, 1]
    else:
        autocorr = 0.5
    
    # 矩估计公式
    kappa = -np.log(max(0.01, autocorr)) / dt
    theta = r_mean
    sigma = np.sqrt(2 * kappa * r_var / theta) if theta > 0 else 0.1
    
    # 确保参数合理
    kappa = max(0.01, min(5, kappa))
    theta = max(0.001, min(0.2, theta))
    sigma = max(0.01, min(0.5, sigma))
    
    print(f"  kappa (均值回复速度): {kappa:.6f}")
    print(f"  theta (长期均值): {theta:.6f}")
    print(f"  sigma (波动率): {sigma:.6f}")
    
    return kappa, theta, sigma

def simulate_cir_paths(kappa, theta, sigma, r0, T, n_paths=10000, dt=1.0):
    """模拟CIR利率路径"""
    print(f"模拟CIR利率路径...")
    
    n_steps = int(T / dt)
    paths = np.zeros((n_paths, n_steps + 1))
    paths[:, 0] = r0
    
    # 使用欧拉离散化（带反射边界）
    for t in range(n_steps):
        # 生成随机冲击
        dW = np.random.normal(0, np.sqrt(dt), n_paths)
        
        # CIR离散化
        drift = kappa * (theta - paths[:, t]) * dt
        diffusion = sigma * np.sqrt(np.maximum(paths[:, t], 0)) * dW
        
        # 更新利率
        paths[:, t+1] = paths[:, t] + drift + diffusion
        
        # 确保利率非负（反射边界）
        paths[:, t+1] = np.maximum(paths[:, t+1], 0.001)
    
    return paths

def calculate_discount_factors(rate_paths, dt=1.0):
    """计算贴现因子"""
    print("计算贴现因子...")
    
    n_paths, n_steps = rate_paths.shape
    # 贴现因子从t=1开始（排除初始时间点）
    discount_factors = np.zeros((n_paths, n_steps - 1))
    
    for i in range(n_paths):
        # 使用梯形法则近似积分
        for t in range(1, n_steps):  # 从1开始，排除t=0
            # 累计利率从0到t
            cumulative_rate = np.trapz(rate_paths[i, :t+1], dx=dt)
            discount_factors[i, t-1] = np.exp(-cumulative_rate)
    
    return discount_factors

def main():
    """主函数"""
    print("=== CIR随机利率模型分析开始 ===")
    
    # 加载预处理数据
    with open('results/preprocessed_data.pkl', 'rb') as f:
        data = pickle.load(f)
    
    ir_df = data['ir_df']
    rates = ir_df['r'].values
    
    print(f"利率数据范围: {ir_df.index[0]}-{ir_df.index[-1]}")
    print(f"利率数据形状: {rates.shape}")
    print(f"利率范围: [{rates.min():.4f}, {rates.max():.4f}]")
    print(f"平均利率: {rates.mean():.4f}")
    print(f"利率标准差: {rates.std():.4f}")
    
    # 1. 估计CIR参数
    print("\n1. 估计CIR参数...")
    try:
        kappa, theta, sigma = cir_mle_estimation(rates)
    except Exception as e:
        print(f"  MLE估计失败: {e}")
        print(f"  使用矩估计...")
        kappa, theta, sigma = cir_moment_estimation(rates)
    
    # 检查Feller条件：2*kappa*theta > sigma^2
    feller_condition = 2 * kappa * theta > sigma**2
    print(f"  Feller条件 (2κθ > σ²): {feller_condition}")
    if not feller_condition:
        print(f"  警告: Feller条件不满足，利率可能达到零边界")
    
    # 2. 模拟利率路径（2024-2053）
    print("\n2. 模拟利率路径...")
    forecast_years = list(range(2024, 2054))
    T = len(forecast_years)  # 30年
    r0 = rates[-1]  # 使用2023年利率作为起点
    
    n_paths = 10000
    rate_paths = simulate_cir_paths(kappa, theta, sigma, r0, T, n_paths=n_paths)
    
    print(f"  模拟路径形状: {rate_paths.shape}")
    print(f"  初始利率: {r0:.4f}")
    print(f"  模拟利率均值范围: [{rate_paths.mean(axis=0).min():.4f}, {rate_paths.mean(axis=0).max():.4f}]")
    
    # 3. 计算贴现因子
    print("\n3. 计算贴现因子...")
    discount_factors = calculate_discount_factors(rate_paths)
    
    print(f"  贴现因子形状: {discount_factors.shape}")
    print(f"  贴现因子范围: [{discount_factors.min():.6f}, {discount_factors.max():.6f}]")
    
    # 4. 保存结果
    print("\n4. 保存结果...")
    os.makedirs('results', exist_ok=True)
    
    # 保存CIR参数
    cir_params = {
        'kappa': kappa,
        'theta': theta,
        'sigma': sigma,
        'r0': r0,
        'feller_condition': feller_condition,
        'forecast_years': forecast_years,
        'n_paths': n_paths
    }
    
    with open('results/cir_params.pkl', 'wb') as f:
        pickle.dump(cir_params, f)
    
    # 保存参数表格
    params_df = pd.DataFrame({
        '参数': ['kappa', 'theta', 'sigma', 'r0', 'Feller条件'],
        '值': [kappa, theta, sigma, r0, feller_condition],
        '描述': ['均值回复速度', '长期均值', '波动率', '初始利率', '2κθ > σ²']
    })
    params_df.to_csv('results/Table5.1_CIR_params.csv', index=False)
    print(f"  参数表保存至: results/Table5.1_CIR_params.csv")
    
    # 保存模拟路径（抽样保存）
    sample_paths = rate_paths[:100, 1:]  # 保存前100条路径，排除初始时间点
    sample_df = pd.DataFrame(sample_paths.T, index=forecast_years)
    sample_df.to_csv('results/cir_simulated_paths_sample.csv')
    
    # 保存贴现因子（抽样）
    sample_discount = discount_factors[:100]
    discount_df = pd.DataFrame(sample_discount.T, index=forecast_years)
    discount_df.to_csv('results/discount_factors_sample.csv')
    
    # 保存完整结果供后续使用
    cir_results = {
        'kappa': kappa,
        'theta': theta,
        'sigma': sigma,
        'r0': r0,
        'rate_paths': rate_paths,
        'discount_factors': discount_factors,
        'forecast_years': forecast_years
    }
    
    with open('results/cir_results.pkl', 'wb') as f:
        pickle.dump(cir_results, f)
    
    # 5. 生成图表
    print("\n5. 生成图表...")
    plt.figure(figsize=(14, 10))
    
    # 子图1: 历史利率与CIR拟合
    plt.subplot(2, 3, 1)
    plt.plot(ir_df.index, rates, 'b-o', linewidth=2, markersize=4, label='历史利率')
    plt.axhline(y=theta, color='r', linestyle='--', linewidth=2, label=f'长期均值θ={theta:.4f}')
    plt.xlabel('年份')
    plt.ylabel('利率')
    plt.title('历史利率与CIR长期均值 (1996-2023)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # 子图2: 模拟利率路径（50条样本）
    plt.subplot(2, 3, 2)
    for i in range(min(50, n_paths)):
        plt.plot(forecast_years, rate_paths[i, 1:], alpha=0.1, color='blue')
    
    # 绘制均值路径
    mean_path = rate_paths[:, 1:].mean(axis=0)
    plt.plot(forecast_years, mean_path, 'r-', linewidth=3, label='均值路径')
    plt.xlabel('年份')
    plt.ylabel('利率')
    plt.title('CIR模拟利率路径 (2024-2053, 50条样本)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # 子图3: 利率分布（2053年）
    plt.subplot(2, 3, 3)
    final_rates = rate_paths[:, -1]
    plt.hist(final_rates, bins=50, alpha=0.7, edgecolor='black')
    plt.axvline(x=final_rates.mean(), color='r', linestyle='--', linewidth=2, label=f'均值={final_rates.mean():.4f}')
    plt.xlabel('2053年利率')
    plt.ylabel('频数')
    plt.title('2053年利率分布')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # 子图4: 贴现因子路径（50条样本）
    plt.subplot(2, 3, 4)
    for i in range(min(50, n_paths)):
        plt.plot(forecast_years, discount_factors[i], alpha=0.1, color='green')
    
    mean_discount = discount_factors.mean(axis=0)
    plt.plot(forecast_years, mean_discount, 'r-', linewidth=3, label='均值路径')
    plt.xlabel('年份')
    plt.ylabel('贴现因子')
    plt.title('贴现因子路径 (2024-2053, 50条样本)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # 子图5: 贴现因子分布（2053年）
    plt.subplot(2, 3, 5)
    final_discount = discount_factors[:, -1]
    plt.hist(final_discount, bins=50, alpha=0.7, edgecolor='black', color='green')
    plt.axvline(x=final_discount.mean(), color='r', linestyle='--', linewidth=2, label=f'均值={final_discount.mean():.4f}')
    plt.xlabel('2053年贴现因子')
    plt.ylabel('频数')
    plt.title('2053年贴现因子分布')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # 子图6: 参数敏感性分析
    plt.subplot(2, 3, 6)
    # 模拟不同kappa值的影响
    kappa_values = [kappa * 0.5, kappa, kappa * 1.5]
    colors = ['blue', 'red', 'green']
    
    for kappa_val, color in zip(kappa_values, colors):
        test_paths = simulate_cir_paths(kappa_val, theta, sigma, r0, T, n_paths=1000)
        mean_test = test_paths[:, 1:].mean(axis=0)  # 排除初始时间点
        plt.plot(forecast_years, mean_test, color=color, linewidth=2, label=f'κ={kappa_val:.3f}')
    
    plt.xlabel('年份')
    plt.ylabel('利率')
    plt.title('不同κ值的利率路径均值')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('results/Fig5.1_CIR_simulated_paths.png', dpi=300, bbox_inches='tight')
    print(f"  图表保存至: results/Fig5.1_CIR_simulated_paths.png")
    
    # 6. 输出关键统计量
    print("\n6. 关键统计量:")
    print(f"  初始利率 (2023): {r0:.4f}")
    print(f"  长期均值θ: {theta:.4f}")
    print(f"  均值回复速度κ: {kappa:.4f}")
    print(f"  波动率σ: {sigma:.4f}")
    print(f"  2053年利率均值: {final_rates.mean():.4f}")
    print(f"  2053年利率标准差: {final_rates.std():.4f}")
    print(f"  2053年贴现因子均值: {final_discount.mean():.4f}")
    print(f"  2053年贴现因子标准差: {final_discount.std():.4f}")
    
    # 计算利率路径的相关性
    if n_paths > 1:
        # 计算不同年份利率的相关性
        corr_matrix = np.corrcoef(rate_paths.T)
        avg_corr = np.mean(corr_matrix[np.triu_indices_from(corr_matrix, k=1)])
        print(f"  利率路径平均相关性: {avg_corr:.4f}")
    
    print("\n=== CIR随机利率模型分析完成 ===")
    return cir_results

if __name__ == '__main__':
    results = main()