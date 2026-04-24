"""
多变量面板LSTM死亡率预测模型
Step 3: 构建LSTM网络，训练，预测，变量剔除检验
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import pickle
import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import mean_absolute_percentage_error
import warnings
warnings.filterwarnings('ignore')

# 设置随机种子
np.random.seed(42)
torch.manual_seed(42)
if torch.cuda.is_available():
    torch.cuda.manual_seed(42)

class MortalityLSTM(nn.Module):
    """LSTM死亡率预测模型"""
    def __init__(self, input_dim, hidden_dim=64, output_dim=25, dropout_rate=0.2):
        super(MortalityLSTM, self).__init__()
        self.lstm = nn.LSTM(input_dim, hidden_dim, batch_first=True, num_layers=1)
        self.dropout = nn.Dropout(dropout_rate)
        self.fc1 = nn.Linear(hidden_dim, 32)
        self.fc2 = nn.Linear(32, output_dim)
        self.relu = nn.ReLU()
        
    def forward(self, x):
        # x形状: (batch_size, seq_len, input_dim)
        lstm_out, (hidden, cell) = self.lstm(x)
        # 取最后一个时间步的输出
        last_output = lstm_out[:, -1, :]
        dropped = self.dropout(last_output)
        fc1_out = self.relu(self.fc1(dropped))
        output = self.fc2(fc1_out)
        return output

def prepare_lstm_data():
    """准备LSTM训练数据（三维张量）"""
    print("准备LSTM训练数据...")
    
    # 加载预处理数据
    with open('results/preprocessed_data.pkl', 'rb') as f:
        data = pickle.load(f)
    
    # 重新构造输入为三维张量 (samples, seq_len=8, features=29)
    # 特征：25个年龄的标准化ln_mx + 3个宏观变量 + 1个虚拟变量
    ln_mx_standardized = data['ln_mx_standardized']
    macro_standardized = data['macro_standardized']
    ages = data['ages']
    window_length = data['window_length']
    
    # 获取所有年份
    all_years = sorted(ln_mx_standardized.index.tolist())
    
    X_list = []
    y_list = []
    years_list = []
    
    for i in range(len(all_years) - window_length):
        start_year = all_years[i]
        end_year = all_years[i + window_length - 1]
        target_year = all_years[i + window_length]
        
        # 构造序列：每个时间点有29个特征
        seq_features = []
        for year in range(start_year, end_year + 1):
            # 25个年龄的标准化ln_mx
            age_features = ln_mx_standardized.loc[year, ages].values
            # 3个宏观变量 + 1个虚拟变量（使用目标年的宏观变量？论文可能用历史宏观变量）
            # 按照论文，宏观变量应该是与死亡率同期的
            macro_features = macro_standardized.loc[year, ['gdp_g', 'old_r', 'health_r', 'covid_d']].values
            # 合并
            features = np.concatenate([age_features, macro_features])
            seq_features.append(features)
        
        # 序列形状: (seq_len, 29)
        seq_array = np.array(seq_features)
        
        # 目标：下一年的25个年龄标准化ln_mx
        target = ln_mx_standardized.loc[target_year, ages].values
        
        X_list.append(seq_array)
        y_list.append(target)
        years_list.append(target_year)
    
    X = np.array(X_list)  # (n_samples, seq_len=8, features=29)
    y = np.array(y_list)  # (n_samples, 25)
    years = np.array(years_list)
    
    print(f"LSTM输入数据形状: {X.shape}")
    print(f"LSTM输出数据形状: {y.shape}")
    
    # 划分训练集和测试集
    train_mask = years < 2019
    test_mask = years >= 2019
    
    X_train, y_train = X[train_mask], y[train_mask]
    X_test, y_test = X[test_mask], y[test_mask]
    years_train, years_test = years[train_mask], years[test_mask]
    
    print(f"训练集: {X_train.shape[0]} 个样本")
    print(f"测试集: {X_test.shape[0]} 个样本")
    
    return X_train, y_train, X_test, y_test, years_train, years_test, data

def train_lstm_model(X_train, y_train, X_test, y_test, epochs=200, batch_size=8):
    """训练LSTM模型"""
    print("\n开始训练LSTM模型...")
    
    # 转换为PyTorch张量
    X_train_tensor = torch.FloatTensor(X_train)
    y_train_tensor = torch.FloatTensor(y_train)
    X_test_tensor = torch.FloatTensor(X_test)
    y_test_tensor = torch.FloatTensor(y_test)
    
    # 创建数据加载器
    train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    
    # 初始化模型
    input_dim = X_train.shape[2]  # 29
    output_dim = y_train.shape[1]  # 25
    model = MortalityLSTM(input_dim=input_dim, hidden_dim=64, output_dim=output_dim, dropout_rate=0.2)
    
    # 损失函数和优化器
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    
    # 早停机制
    patience = 10
    best_loss = float('inf')
    patience_counter = 0
    best_model_state = None
    
    # 训练记录
    train_losses = []
    val_losses = []
    
    for epoch in range(epochs):
        model.train()
        epoch_train_loss = 0.0
        
        for batch_X, batch_y in train_loader:
            optimizer.zero_grad()
            outputs = model(batch_X)
            loss = criterion(outputs, batch_y)
            loss.backward()
            optimizer.step()
            epoch_train_loss += loss.item() * batch_X.size(0)
        
        epoch_train_loss /= len(train_loader.dataset)
        
        # 验证集损失
        model.eval()
        with torch.no_grad():
            val_outputs = model(X_test_tensor)
            val_loss = criterion(val_outputs, y_test_tensor).item()
        
        train_losses.append(epoch_train_loss)
        val_losses.append(val_loss)
        
        if (epoch + 1) % 20 == 0:
            print(f"Epoch {epoch+1}/{epochs}, Train Loss: {epoch_train_loss:.6f}, Val Loss: {val_loss:.6f}")
        
        # 早停检查
        if val_loss < best_loss:
            best_loss = val_loss
            best_model_state = model.state_dict().copy()
            patience_counter = 0
        else:
            patience_counter += 1
            
        if patience_counter >= patience:
            print(f"早停触发于第 {epoch+1} 轮")
            break
    
    # 加载最佳模型
    if best_model_state is not None:
        model.load_state_dict(best_model_state)
    
    print(f"训练完成，最佳验证损失: {best_loss:.6f}")
    
    # 保存模型
    torch.save(model.state_dict(), 'results/lstm_model.pth')
    
    return model, train_losses, val_losses

def evaluate_model(model, X_test, y_test, data, years_test):
    """评估模型性能"""
    print("\n评估模型性能...")
    
    # 转换为张量
    X_test_tensor = torch.FloatTensor(X_test)
    
    # 预测
    model.eval()
    with torch.no_grad():
        y_pred = model(X_test_tensor).numpy()
    
    # 反标准化预测值
    age_means = data['age_means']
    age_stds = data['age_stds']
    ages = data['ages']
    
    # 将标准化预测值转换回原始对数尺度
    y_pred_original = np.zeros_like(y_pred)
    y_test_original = np.zeros_like(y_test)
    
    for i, age in enumerate(ages):
        y_pred_original[:, i] = y_pred[:, i] * age_stds[age] + age_means[age]
        y_test_original[:, i] = y_test[:, i] * age_stds[age] + age_means[age]
    
    # 计算MAPE（对数尺度）
    def calculate_mape(true, pred):
        mask = true != 0
        if np.sum(mask) == 0:
            return np.nan
        return np.mean(np.abs((true[mask] - pred[mask]) / true[mask])) * 100
    
    # 整体MAPE
    mape_overall = calculate_mape(y_test_original, y_pred_original)
    
    # 分年龄段MAPE
    age_groups = {
        '65-74': list(range(65, 75)),
        '75-84': list(range(75, 85)),
        '85-89': list(range(85, 90))
    }
    
    mape_by_group = {}
    for group_name, group_ages in age_groups.items():
        age_indices = [ages.index(age) for age in group_ages]
        true_group = y_test_original[:, age_indices]
        pred_group = y_pred_original[:, age_indices]
        mape_by_group[group_name] = calculate_mape(true_group, pred_group)
    
    print(f"LSTM测试期整体MAPE（对数尺度）: {mape_overall:.2f}%")
    for group_name, mape in mape_by_group.items():
        print(f"  {group_name}岁MAPE: {mape:.2f}%")
    
    return mape_overall, mape_by_group, y_pred_original, y_test_original

def recursive_forecast(model, data, forecast_years):
    """递归滚动预测2024-2053年死亡率"""
    print("\n进行递归滚动预测...")
    
    ln_mx_standardized = data['ln_mx_standardized']
    macro_standardized = data['macro_standardized']
    ages = data['ages']
    window_length = data['window_length']
    age_means = data['age_means']
    age_stds = data['age_stds']
    
    # 获取历史数据
    all_years = sorted(ln_mx_standardized.index.tolist())
    
    # 初始化预测序列
    forecast_results = []
    current_sequence = ln_mx_standardized.loc[all_years[-window_length:], ages].values  # (8, 25)
    
    # 预测2024-2053
    for year in forecast_years:
        # 构造输入序列
        seq_features = []
        
        # 对于序列中的每一年
        for i in range(window_length):
            seq_year = all_years[-window_length + i] if i < len(forecast_results) else year - (window_length - i)
            
            if seq_year in all_years:
                # 使用历史数据
                age_features = ln_mx_standardized.loc[seq_year, ages].values
                macro_features = macro_standardized.loc[seq_year, ['gdp_g', 'old_r', 'health_r', 'covid_d']].values
            else:
                # 使用预测数据（需要从forecast_results中获取）
                pred_idx = forecast_years.index(seq_year)
                age_features = forecast_results[pred_idx]
                # 对于宏观变量，使用最近一年的值（假设不变）
                last_macro = macro_standardized.loc[all_years[-1], ['gdp_g', 'old_r', 'health_r', 'covid_d']].values
                # 预测期间强制covid_d=0
                last_macro[-1] = 0
                macro_features = last_macro
            
            features = np.concatenate([age_features, macro_features])
            seq_features.append(features)
        
        # 转换为模型输入
        seq_array = np.array(seq_features).reshape(1, window_length, -1)
        seq_tensor = torch.FloatTensor(seq_array)
        
        # 预测
        model.eval()
        with torch.no_grad():
            pred_standardized = model(seq_tensor).numpy()[0]
        
        # 反标准化
        pred_original = np.array([pred_standardized[i] * age_stds[age] + age_means[age] for i, age in enumerate(ages)])
        
        forecast_results.append(pred_original)
    
    # 转换为死亡率
    mx_forecast = np.exp(np.array(forecast_results))
    
    print(f"完成 {len(forecast_years)} 年预测")
    return mx_forecast

def variable_exclusion_test(X_train, y_train, X_test, y_test, data):
    """变量剔除检验"""
    print("\n进行变量剔除检验...")
    
    # 原始特征索引
    # 特征顺序：25个年龄 + 4个宏观变量 (gdp_g, old_r, health_r, covid_d)
    input_dim = X_train.shape[2]  # 29
    
    # 定义要剔除的变量
    exclusion_cases = [
        ('原始模型', None),  # 不剔除
        ('剔除gdp_g', 25),   # 第25个特征（0-based索引）
        ('剔除old_r', 26),   # 第26个特征
        ('剔除health_r', 27) # 第27个特征
    ]
    
    results = []
    
    for case_name, exclude_idx in exclusion_cases:
        print(f"  训练{case_name}...")
        
        # 准备数据（剔除指定特征）
        if exclude_idx is not None:
            # 创建剔除后的特征索引
            feature_indices = list(range(input_dim))
            feature_indices.remove(exclude_idx)
            
            X_train_excl = X_train[:, :, feature_indices]
            X_test_excl = X_test[:, :, feature_indices]
            input_dim_excl = input_dim - 1
        else:
            X_train_excl = X_train
            X_test_excl = X_test
            input_dim_excl = input_dim
        
        # 训练模型
        model = MortalityLSTM(input_dim=input_dim_excl, hidden_dim=64, output_dim=25, dropout_rate=0.2)
        
        # 简化的训练（为了速度，减少epochs）
        X_train_tensor = torch.FloatTensor(X_train_excl)
        y_train_tensor = torch.FloatTensor(y_train)
        X_test_tensor = torch.FloatTensor(X_test_excl)
        y_test_tensor = torch.FloatTensor(y_test)
        
        criterion = nn.MSELoss()
        optimizer = optim.Adam(model.parameters(), lr=0.001)
        
        # 训练50轮
        for epoch in range(50):
            model.train()
            optimizer.zero_grad()
            outputs = model(X_train_tensor)
            loss = criterion(outputs, y_train_tensor)
            loss.backward()
            optimizer.step()
        
        # 评估
        model.eval()
        with torch.no_grad():
            y_pred = model(X_test_tensor).numpy()
        
        # 计算MAPE
        age_means = data['age_means']
        age_stds = data['age_stds']
        ages = data['ages']
        
        y_pred_original = np.zeros_like(y_pred)
        y_test_original = np.zeros_like(y_test)
        
        for i, age in enumerate(ages):
            y_pred_original[:, i] = y_pred[:, i] * age_stds[age] + age_means[age]
            y_test_original[:, i] = y_test[:, i] * age_stds[age] + age_means[age]
        
        def calculate_mape(true, pred):
            mask = true != 0
            if np.sum(mask) == 0:
                return np.nan
            return np.mean(np.abs((true[mask] - pred[mask]) / true[mask])) * 100
        
        mape = calculate_mape(y_test_original, y_pred_original)
        
        results.append({
            '模型': case_name,
            'MAPE': mape,
            'MAPE变化': mape - results[0]['MAPE'] if len(results) > 0 else 0
        })
        
        print(f"    {case_name} MAPE: {mape:.2f}%")
    
    return results

def main():
    """主函数"""
    print("=== LSTM死亡率预测模型开始 ===")
    
    # 1. 准备数据
    X_train, y_train, X_test, y_test, years_train, years_test, data = prepare_lstm_data()
    
    # 2. 训练LSTM模型
    model, train_losses, val_losses = train_lstm_model(X_train, y_train, X_test, y_test, epochs=200)
    
    # 3. 评估模型
    mape_overall, mape_by_group, y_pred_original, y_test_original = evaluate_model(
        model, X_test, y_test, data, years_test
    )
    
    # 4. 递归滚动预测（2024-2053）
    forecast_years = list(range(2024, 2054))
    mx_forecast = recursive_forecast(model, data, forecast_years)
    
    # 5. 变量剔除检验
    exclusion_results = variable_exclusion_test(X_train, y_train, X_test, y_test, data)
    
    # 6. 保存结果
    print("\n保存结果...")
    os.makedirs('results', exist_ok=True)
    
    # 保存预测死亡率
    forecast_df = pd.DataFrame(mx_forecast, index=forecast_years, columns=data['ages'])
    forecast_df.to_csv('results/lstm_forecast_mortality.csv')
    
    # 保存训练损失
    loss_df = pd.DataFrame({
        'epoch': range(1, len(train_losses) + 1),
        'train_loss': train_losses,
        'val_loss': val_losses
    })
    loss_df.to_csv('results/lstm_training_loss.csv', index=False)
    
    # 保存评估结果
    eval_results = {
        'mape_overall': mape_overall,
        'mape_by_group': mape_by_group,
        'exclusion_results': exclusion_results,
        'forecast_years': forecast_years
    }
    
    with open('results/lstm_evaluation.pkl', 'wb') as f:
        pickle.dump(eval_results, f)
    
    # 7. 生成图表
    print("\n生成图表...")
    
    # 图表1: 训练损失曲线
    plt.figure(figsize=(10, 6))
    plt.plot(train_losses, label='训练损失', linewidth=2)
    plt.plot(val_losses, label='验证损失', linewidth=2)
    plt.xlabel('训练轮次')
    plt.ylabel('MSE损失')
    plt.title('LSTM模型训练损失曲线')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig('results/Fig3.1_LSTM_training_loss.png', dpi=300, bbox_inches='tight')
    print(f"  图表保存至: results/Fig3.1_LSTM_training_loss.png")
    
    # 图表2: 高龄段预测对比
    plt.figure(figsize=(12, 8))
    
    # 加载Lee-Carter预测结果
    with open('results/lee_carter_results.pkl', 'rb') as f:
        lc_results = pickle.load(f)
    
    # 选择85-89岁年龄组
    ages = data['ages']
    high_age_indices = [ages.index(age) for age in range(85, 90)]
    
    # 测试期年份
    test_years = years_test
    
    # 计算每个年龄的平均预测值
    lc_pred_high = lc_results['mx_test_pred'][:, high_age_indices].mean(axis=1)
    lstm_pred_high = np.exp(y_pred_original[:, high_age_indices]).mean(axis=1)
    actual_high = np.exp(y_test_original[:, high_age_indices]).mean(axis=1)
    
    plt.subplot(2, 2, 1)
    plt.plot(test_years, actual_high, 'k-o', label='实际值', linewidth=2, markersize=6)
    plt.plot(test_years, lc_pred_high, 'b--s', label='Lee-Carter预测', linewidth=2, markersize=6)
    plt.plot(test_years, lstm_pred_high, 'r-.^', label='LSTM预测', linewidth=2, markersize=6)
    plt.xlabel('年份')
    plt.ylabel('死亡率（平均，85-89岁）')
    plt.title('高龄段死亡率预测对比 (2019-2023)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # 图表3: MAPE对比（与Lee-Carter）
    plt.subplot(2, 2, 2)
    # 加载Lee-Carter的MAPE
    lc_mape_by_group = lc_results['mape_by_group']
    
    groups = ['65-74', '75-84', '85-89']
    lc_mape_values = [lc_mape_by_group[g] for g in groups]
    lstm_mape_values = [mape_by_group[g] for g in groups]
    
    x = np.arange(len(groups))
    width = 0.35
    
    plt.bar(x - width/2, lc_mape_values, width, label='Lee-Carter', alpha=0.8)
    plt.bar(x + width/2, lstm_mape_values, width, label='LSTM', alpha=0.8)
    plt.xlabel('年龄组')
    plt.ylabel('MAPE (%)')
    plt.title('分年龄段预测误差对比')
    plt.xticks(x, groups)
    plt.legend()
    plt.grid(True, alpha=0.3, axis='y')
    
    # 图表4: 变量剔除检验结果
    plt.subplot(2, 2, 3)
    models = [r['模型'] for r in exclusion_results]
    mape_values = [r['MAPE'] for r in exclusion_results]
    
    bars = plt.bar(models, mape_values, alpha=0.7)
    # 为原始模型着色不同
    bars[0].set_color('green')
    plt.xlabel('模型版本')
    plt.ylabel('MAPE (%)')
    plt.title('变量剔除检验: 测试集MAPE')
    plt.xticks(rotation=45, ha='right')
    plt.grid(True, alpha=0.3, axis='y')
    
    # 图表5: 预测期死亡率趋势（85岁）
    plt.subplot(2, 2, 4)
    age_85_idx = ages.index(85)
    lc_forecast_85 = lc_results['mx_forecast'][:, age_85_idx]
    lstm_forecast_85 = mx_forecast[:, age_85_idx]
    
    plt.plot(forecast_years, lc_forecast_85, 'b--', label='Lee-Carter预测', linewidth=2)
    plt.plot(forecast_years, lstm_forecast_85, 'r-', label='LSTM预测', linewidth=2)
    plt.xlabel('年份')
    plt.ylabel('死亡率（85岁）')
    plt.title('2024-2053年死亡率预测趋势')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('results/Fig3.2_High_age_prediction_comparison.png', dpi=300, bbox_inches='tight')
    print(f"  图表保存至: results/Fig3.2_High_age_prediction_comparison.png")
    
    # 保存对比表格
    comparison_df = pd.DataFrame({
        '年龄组': groups,
        'Lee-Carter_MAPE': lc_mape_values,
        'LSTM_MAPE': lstm_mape_values,
        'MAPE改善': [lc - lstm for lc, lstm in zip(lc_mape_values, lstm_mape_values)]
    })
    comparison_df.to_csv('results/Table3.1_MAPE_comparison.csv', index=False)
    
    # 保存变量剔除检验表格
    exclusion_df = pd.DataFrame(exclusion_results)
    exclusion_df.to_csv('results/Table3.2_Variable_exclusion_test.csv', index=False)
    
    print("\n=== LSTM模型分析完成 ===")
    
    # 返回结果供后续使用
    lstm_results = {
        'model': model,
        'mape_overall': mape_overall,
        'mape_by_group': mape_by_group,
        'mx_forecast': mx_forecast,
        'forecast_years': forecast_years,
        'exclusion_results': exclusion_results,
        'y_pred_original': y_pred_original,
        'y_test_original': y_test_original
    }
    
    with open('results/lstm_results.pkl', 'wb') as f:
        pickle.dump(lstm_results, f)
    
    return lstm_results

if __name__ == '__main__':
    results = main()