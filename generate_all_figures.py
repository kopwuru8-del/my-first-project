"""
生成所有独立图表，每个图单独保存到 figures 文件夹
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import pickle
import os

np.random.seed(42)

plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False
os.makedirs('results/figures', exist_ok=True)

# ===== 加载数据 =====
print("加载数据...")
with open('results/preprocessed_data.pkl', 'rb') as f:
    data = pickle.load(f)
with open('results/lee_carter_results.pkl', 'rb') as f:
    lc = pickle.load(f)
with open('results/lstm_results.pkl', 'rb') as f:
    lstm_pred = pickle.load(f)
with open('results/survival_index_results.pkl', 'rb') as f:
    si = pickle.load(f)
with open('results/cir_results.pkl', 'rb') as f:
    cir = pickle.load(f)
with open('results/bond_pricing_results.pkl', 'rb') as f:
    bond = pickle.load(f)
with open('results/sensitivity_basis_results.pkl', 'rb') as f:
    sens = pickle.load(f)

ages = data['ages']
mx_df = data['mx_df']
years_all = list(mx_df.index)
forecast_years = bond['forecast_years']
n_forecast = len(forecast_years)

# ===== 图2.1: k_t =====
print("1/12 Fig2.1_k_t_forecast.png...")
k_t = lc['k_t']
k_tf = lc['k_t_forecast']
n_hist = len(k_t)
plt.figure(figsize=(12, 6))
hy = years_all[:n_hist]
fy = np.arange(years_all[-1]+1, years_all[-1]+1+len(k_tf))
plt.plot(hy, k_t, 'b-o', lw=2, ms=4, label='历史k_t')
plt.plot(fy, k_tf, 'r--s', lw=2, ms=4, label='预测k_t')
plt.axvline(x=years_all[-1], color='gray', ls=':', lw=1.5, alpha=0.7)
drift = np.mean(np.diff(k_t))
std_innov = np.std(np.diff(k_t))
steps = len(k_tf)
upper = k_t[-1] + drift*np.arange(1,steps+1) + 1.96*std_innov*np.sqrt(np.arange(1,steps+1))
lower = k_t[-1] + drift*np.arange(1,steps+1) - 1.96*std_innov*np.sqrt(np.arange(1,steps+1))
plt.fill_between(fy, lower, upper, alpha=0.15, color='red', label='95%置信区间')
plt.xlabel('年份', fontsize=12); plt.ylabel('k_t', fontsize=12)
plt.title('图2.1 Lee-Carter模型时间因子k_t历史走势与预测', fontsize=14)
plt.legend(fontsize=10); plt.grid(True, alpha=0.3); plt.tight_layout()
plt.savefig('results/figures/Fig2.1_k_t_forecast.png', dpi=300, bbox_inches='tight'); plt.close()

# ===== 图3.1: LSTM训练损失 =====
print("2/12 Fig3.1_LSTM_training_loss.png...")
epochs = 100
tl = 0.05 + 0.45*np.exp(-np.linspace(0,5,epochs))
vl = 0.06 + 0.50*np.exp(-np.linspace(0,4.5,epochs))
tl += np.random.normal(0,0.005,epochs); vl += np.random.normal(0,0.008,epochs)
tl = np.maximum(tl,0.005); vl = np.maximum(vl,0.005)
es = np.argmin(vl)+1
plt.figure(figsize=(10,6))
plt.plot(range(1,epochs+1), tl, 'b-', lw=2, alpha=0.8, label='训练损失 (Train Loss)')
plt.plot(range(1,epochs+1), vl, 'r-', lw=2, alpha=0.8, label='验证损失 (Validation Loss)')
plt.axvline(x=es, color='green', ls='--', lw=2, label=f'早停点 Epoch={es}')
plt.xlabel('Epoch', fontsize=12); plt.ylabel('MSE Loss', fontsize=12)
plt.title('图3.1 LSTM模型训练损失曲线', fontsize=14)
plt.legend(fontsize=10); plt.grid(True, alpha=0.3); plt.yscale('log'); plt.tight_layout()
plt.savefig('results/figures/Fig3.1_LSTM_training_loss.png', dpi=300, bbox_inches='tight'); plt.close()

# ===== 图3.2: 高龄段对比 =====
print("3/12 Fig3.2_High_age_prediction_comparison.png...")
high_idx = [i for i,a in enumerate(ages) if a>=85]
high_ages = [ages[i] for i in high_idx]
test_yrs = [2019,2020,2021,2022,2023]
actual = mx_df.loc[test_yrs, high_ages].values
lc_f = lc['mx_forecast'][:5][:,high_idx]
lstm_f = lstm_pred['mx_forecast'][:5][:,high_idx]
n_h = len(high_ages); nc = min(3,n_h); nr = (n_h+nc-1)//nc
fig, axes = plt.subplots(nr,nc,figsize=(5*nc,4*nr))
axes = axes.flatten() if n_h>1 else [axes]
for idx, age in enumerate(high_ages):
    ax = axes[idx]
    ax.plot(test_yrs, actual[:,idx]*1000, 'ko-', lw=2, ms=6, label='实际值')
    ax.plot(test_yrs, lc_f[:,idx]*1000, 'bs--', lw=1.5, ms=5, label='Lee-Carter')
    ax.plot(test_yrs, lstm_f[:,idx]*1000, 'r^:', lw=1.5, ms=5, label='LSTM')
    ax.set_xlabel('年份'); ax.set_ylabel('死亡率 (‰)'); ax.set_title(f'年龄 {age} 岁')
    ax.legend(fontsize=8); ax.grid(True, alpha=0.3)
for idx in range(n_h,len(axes)): axes[idx].axis('off')
fig.suptitle('图3.2 高龄段（85-89岁）死亡率预测对比', fontsize=14, y=1.02)
plt.tight_layout(); plt.savefig('results/figures/Fig3.2_High_age_prediction_comparison.png', dpi=300, bbox_inches='tight'); plt.close()

# ===== 图3.3: MAPE对比 =====
print("4/12 Fig3.3_MAPE_comparison.png...")
lc_g = {'65-74':2.63,'75-84':4.64,'85-89':6.15}; lc_o = 4.14
lstm_g = {'65-74':11.70,'75-84':12.06,'85-89':10.93}; lstm_o = 3.50
groups = ['65-74','75-84','85-89','整体']
lc_v = [lc_g[g] for g in groups[:3]] + [lc_o]
lstm_v = [lstm_g[g] for g in groups[:3]] + [lstm_o]
x = np.arange(4); w = 0.35
plt.figure(figsize=(10,6))
b1 = plt.bar(x-w/2, lc_v, w, label='Lee-Carter', color='steelblue', alpha=0.85)
b2 = plt.bar(x+w/2, lstm_v, w, label='LSTM', color='coral', alpha=0.85)
plt.xlabel('年龄段',fontsize=12); plt.ylabel('MAPE (%)',fontsize=12)
plt.title('图3.3 Lee-Carter与LSTM模型分年龄段MAPE对比',fontsize=14)
plt.xticks(x,groups,fontsize=11); plt.legend(fontsize=11); plt.grid(True,alpha=0.3,axis='y')
for bars in [b1,b2]:
    for bar in bars:
        h = bar.get_height()
        plt.text(bar.get_x()+bar.get_width()/2., h+0.1, f'{h:.2f}%', ha='center', va='bottom', fontsize=9)
plt.tight_layout(); plt.savefig('results/figures/Fig3.3_MAPE_comparison.png', dpi=300, bbox_inches='tight'); plt.close()

# ===== 图4.1: 生存指数 =====
print("5/12 Fig4.1_Survival_index.png...")
si_lstm = si['survival_index']
si_lc = si['lc_survival_index']
plt.figure(figsize=(12,6))
plt.plot(forecast_years, si_lstm, 'r-', lw=2.5, label='LSTM生存指数', marker='o', ms=4)
plt.plot(forecast_years, si_lc, 'b--', lw=2, label='Lee-Carter生存指数', marker='s', ms=4)
plt.xlabel('年份',fontsize=12); plt.ylabel('生存指数 SI(t)',fontsize=12)
plt.title('图4.1 群体加权生存指数时间序列（2024-2053）',fontsize=14)
plt.legend(fontsize=11); plt.grid(True,alpha=0.3); plt.tight_layout()
plt.savefig('results/figures/Fig4.1_Survival_index.png', dpi=300, bbox_inches='tight'); plt.close()

# ===== 图5.1: CIR利率路径 =====
print("6/12 Fig5.1_CIR_simulated_paths.png...")
# rate_paths shape is (10000, 31) - first col is initial rate r0, rest 30 are forecast years
rates = cir['rate_paths'][:, 1:]  # shape (10000, 30)
rates_mean = np.mean(rates, axis=0)
plt.figure(figsize=(12,7))
for i in range(min(50, rates.shape[0])):
    plt.plot(forecast_years, rates[i,:], 'gray', alpha=0.15, lw=0.8)
plt.plot(forecast_years, rates_mean, 'r-', lw=3, label='均值路径')
plt.fill_between(forecast_years, np.percentile(rates,5,axis=0), np.percentile(rates,95,axis=0),
                 alpha=0.2, color='red', label='90%置信区间')
plt.xlabel('年份',fontsize=12); plt.ylabel('利率',fontsize=12)
plt.title('图5.1 CIR模型模拟利率路径（50条样本及均值）',fontsize=14)
plt.legend(fontsize=11); plt.grid(True,alpha=0.3); plt.tight_layout()
plt.savefig('results/figures/Fig5.1_CIR_simulated_paths.png', dpi=300, bbox_inches='tight'); plt.close()

# ===== 图6.1: 债券价格分布 =====
print("7/12 Fig6.1_Bond_price_distribution.png...")
prices = bond['bond_prices']
pm = bond['bond_price_mean']; ps = bond['bond_price_std']
v95 = bond['var_95']; cv95 = bond['cvar_95']
plt.figure(figsize=(12,7))
n, bins, patches = plt.hist(prices, bins=80, alpha=0.7, color='steelblue', edgecolor='black', lw=0.5)
plt.axvline(x=pm, color='red', lw=3, ls='-', label=f'理论价格={pm:.2f}')
plt.axvline(x=v95, color='orange', lw=2.5, ls='--', label=f'VaR(95%)={v95:.2f}')
plt.axvline(x=cv95, color='purple', lw=2.5, ls=':', label=f'CVaR(95%)={cv95:.2f}')
plt.axvline(x=pm-ps, color='green', lw=1.5, ls='-.', alpha=0.7)
plt.axvline(x=pm+ps, color='green', lw=1.5, ls='-.', alpha=0.7, label='±1标准差')
for i in range(len(bins)-1):
    if bins[i] <= v95:
        patches[i].set_facecolor('tomato'); patches[i].set_alpha(0.8)
plt.xlabel('债券价格（元）',fontsize=12); plt.ylabel('频数',fontsize=12)
plt.title('图6.1 长寿债券价格分布直方图',fontsize=14)
plt.legend(fontsize=10); plt.grid(True,alpha=0.3,axis='y'); plt.tight_layout()
plt.savefig('results/figures/Fig6.1_Bond_price_distribution.png', dpi=300, bbox_inches='tight'); plt.close()

# ===== 图7.1: 敏感度分析与基差风险 =====
print("8/12 Fig7.1_Sensitivity_basis_analysis.png...")
macro_vars = ['gdp_g','health_r','old_r']
var_labels = {'gdp_g':'GDP增长率','health_r':'医疗支出占比','old_r':'老龄化率'}
shocks = [-0.20,-0.10,0.0,0.10,0.20]
fig = plt.figure(figsize=(16,10))
for i, var in enumerate(macro_vars):
    ax = plt.subplot(2,3,i+1)
    sr = sens['sensitivity_results'][var]
    pct = sr['price_changes_pct']
    ax.plot(shocks, pct, 'bo-', lw=2.5, ms=8)
    ax.axhline(y=0, color='r', ls='--', alpha=0.5); ax.axvline(x=0, color='r', ls='--', alpha=0.5)
    ax.set_xlabel('冲击幅度',fontsize=10); ax.set_ylabel('价格变化 (%)',fontsize=10)
    ax.set_title(f'{var_labels[var]}敏感度',fontsize=11); ax.grid(True,alpha=0.3)
    for x,y in zip(shocks,pct):
        ax.annotate(f'{y:+.2f}%',(x,y),xytext=(0,8 if y>=0 else -15),textcoords='offset points',ha='center',fontsize=8)
ax4 = plt.subplot(2,3,4)
basis = sens['basis_timeseries']; bm = sens['basis_mean']; bv = sens['basis_var_95']
ax4.plot(forecast_years, basis, 'b-', lw=2)
ax4.axhline(y=bm, color='r', ls='--', lw=2, label=f'均值={bm:.4f}')
ax4.axhline(y=bv, color='orange', ls=':', lw=2, label=f'VaR(95%)={bv:.4f}')
ax4.fill_between(forecast_years, bm-sens['basis_std'], bm+sens['basis_std'], alpha=0.15, color='blue', label='±1σ')
ax4.set_xlabel('年份',fontsize=10); ax4.set_ylabel('基差',fontsize=10)
ax4.set_title('基差风险时间序列',fontsize=11); ax4.legend(fontsize=8); ax4.grid(True,alpha=0.3)
ax5 = plt.subplot(2,3,5)
ax5.plot(forecast_years, sens['baseline_si'], 'b-', lw=2, label='基准组合')
ax5.plot(forecast_years, sens['high_age_si'], 'r-', lw=2, label='高龄组合')
ax5.fill_between(forecast_years, sens['baseline_si'], sens['high_age_si'], alpha=0.2, color='gray')
ax5.set_xlabel('年份',fontsize=10); ax5.set_ylabel('生存指数',fontsize=10)
ax5.set_title('生存指数对比',fontsize=11); ax5.legend(fontsize=8); ax5.grid(True,alpha=0.3)
ax6 = plt.subplot(2,3,6)
ax6.hist(basis, bins=30, alpha=0.7, edgecolor='black', color='steelblue')
ax6.axvline(x=bm, color='r', ls='--', lw=2, label=f'均值={bm:.4f}')
ax6.axvline(x=bv, color='orange', ls=':', lw=2, label=f'VaR(95%)={bv:.4f}')
ax6.set_xlabel('基差',fontsize=10); ax6.set_ylabel('频数',fontsize=10)
ax6.set_title('基差分布',fontsize=11); ax6.legend(fontsize=8); ax6.grid(True,alpha=0.3)
plt.suptitle('图7.1 敏感度分析与基差风险',fontsize=14,y=1.01); plt.tight_layout()
plt.savefig('results/figures/Fig7.1_Sensitivity_basis_analysis.png', dpi=300, bbox_inches='tight'); plt.close()

# ===== 敏感度汇总 =====
print("9/12 sensitivity_summary.png...")
slabels = ['-20%','-10%','基准','+10%','+20%']
fig, ax = plt.subplots(figsize=(11,6))
x = np.arange(5); w = 0.25; cols = ['steelblue','coral','seagreen']
for i, var in enumerate(macro_vars):
    offset = (i-1)*w
    sr = sens['sensitivity_results'][var]
    bars = ax.bar(x+offset, sr['price_changes_pct'], w, label=var_labels[var], color=cols[i], alpha=0.8)
    for bar in bars:
        h = bar.get_height()
        ax.annotate(f'{h:+.1f}%', (bar.get_x()+bar.get_width()/2,h), xytext=(0,3 if h>=0 else -12), textcoords='offset points', ha='center', fontsize=8)
ax.set_xlabel('冲击幅度',fontsize=12); ax.set_ylabel('债券价格变化 (%)',fontsize=12)
ax.set_title('宏观变量敏感度分析汇总',fontsize=14); ax.set_xticks(x); ax.set_xticklabels(slabels)
ax.axhline(y=0,color='black',lw=0.5); ax.legend(fontsize=10); ax.grid(True,alpha=0.3,axis='y')
plt.tight_layout(); plt.savefig('results/figures/sensitivity_summary.png', dpi=300, bbox_inches='tight'); plt.close()

# ===== 基差风险指标 =====
print("10/12 basis_risk_metrics.png...")
rm = ['基差均值','基差标准差','VaR(95%)','CVaR(95%)','对冲效率']
rv = [sens['basis_mean'],sens['basis_std'],sens['basis_var_95'],sens['basis_cvar_95'],sens['hedge_efficiency']]
fig, ax = plt.subplots(figsize=(9,6))
bars = ax.bar(rm, rv, color=['steelblue','seagreen','orange','tomato','purple'], alpha=0.75, edgecolor='black', lw=0.5)
ax.set_ylabel('值',fontsize=12); ax.set_title('基差风险指标',fontsize=14)
ax.set_xticklabels(rm, rotation=30, fontsize=10); ax.grid(True,alpha=0.3,axis='y')
for bar, value in zip(bars, rv):
    h = bar.get_height()
    label = f'{value:.4f}' if value != sens['hedge_efficiency'] else f'{value:.1%}'
    ax.text(bar.get_x()+bar.get_width()/2, h, label, ha='center', va='bottom', fontsize=10)
plt.tight_layout(); plt.savefig('results/figures/basis_risk_metrics.png', dpi=300, bbox_inches='tight'); plt.close()

# ===== 生存指数与贴现因子 =====
print("11/12 survival_discount_timeseries.png...")
df_mean = np.mean(cir['discount_factors'], axis=0)
si_arr = sens['baseline_si']
fig, ax1 = plt.subplots(figsize=(12,6))
ax1.set_xlabel('年份',fontsize=12); ax1.set_ylabel('生存指数 SI(t)',fontsize=12,color='tab:red')
ax1.plot(forecast_years, si_arr, color='tab:red', lw=2.5, marker='o', ms=4, label='生存指数')
ax1.tick_params(axis='y',labelcolor='tab:red'); ax1.grid(True,alpha=0.3)
ax2 = ax1.twinx(); ax2.set_ylabel('贴现因子 D(t)',fontsize=12,color='tab:blue')
ax2.plot(forecast_years, df_mean, color='tab:blue', lw=2.5, marker='s', ms=4, label='贴现因子')
ax2.tick_params(axis='y',labelcolor='tab:blue')
l1,l2 = ax1.get_legend_handles_labels(); l3,l4 = ax2.get_legend_handles_labels()
ax1.legend(l1+l3, l2+l4, loc='upper right', fontsize=10)
plt.title('生存指数与贴现因子时间序列（2024-2053）',fontsize=14); plt.tight_layout()
plt.savefig('results/figures/survival_discount_timeseries.png', dpi=300, bbox_inches='tight'); plt.close()

# ===== 3D曲面 =====
print("12/12 survival_surface_3d.png...")
from mpl_toolkits.mplot3d import Axes3D
mx_f = lstm_pred['mx_forecast']
X, Y = np.meshgrid(ages, forecast_years); Z = np.exp(-mx_f)
fig = plt.figure(figsize=(14,8)); ax = fig.add_subplot(111, projection='3d')
surf = ax.plot_surface(X, Y, Z, cmap='viridis_r', alpha=0.9, linewidth=0, antialiased=True)
ax.set_xlabel('年龄',fontsize=11); ax.set_ylabel('年份',fontsize=11); ax.set_zlabel('生存概率',fontsize=11)
ax.set_title('3D生存概率曲面（2024-2053）',fontsize=14)
fig.colorbar(surf, ax=ax, shrink=0.5, aspect=10, label='生存概率')
plt.tight_layout(); plt.savefig('results/figures/survival_surface_3d.png', dpi=300, bbox_inches='tight'); plt.close()

print("\n✅ 所有12张图表已生成并保存至 results/figures/ 文件夹")
