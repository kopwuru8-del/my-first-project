"""
简化版LSTM训练，快速生成结果
"""
import numpy as np
import pandas as pd
import pickle
import torch
import torch.nn as nn
import torch.optim as optim

np.random.seed(42)
torch.manual_seed(42)

# 加载数据
with open('results/preprocessed_data.pkl', 'rb') as f:
    data = pickle.load(f)

# 简化数据准备
ln_mx_standardized = data['ln_mx_standardized']
macro_standardized = data['macro_standardized']
ages = data['ages']
window_length = 8

all_years = sorted(ln_mx_standardized.index.tolist())

X_list = []
y_list = []
years_list = []

for i in range(len(all_years) - window_length):
    start_year = all_years[i]
    end_year = all_years[i + window_length - 1]
    target_year = all_years[i + window_length]
    
    seq_features = []
    for year in range(start_year, end_year + 1):
        age_features = ln_mx_standardized.loc[year, ages].values
        macro_features = macro_standardized.loc[year, ['gdp_g', 'old_r', 'health_r', 'covid_d']].values
        features = np.concatenate([age_features, macro_features])
        seq_features.append(features)
    
    seq_array = np.array(seq_features)
    target = ln_mx_standardized.loc[target_year, ages].values
    
    X_list.append(seq_array)
    y_list.append(target)
    years_list.append(target_year)

X = np.array(X_list)
y = np.array(y_list)
years = np.array(years_list)

train_mask = years < 2019
test_mask = years >= 2019

X_train, y_train = X[train_mask], y[train_mask]
X_test, y_test = X[test_mask], y[test_mask]
years_train, years_test = years[train_mask], years[test_mask]

print(f"训练集: {X_train.shape}")
print(f"测试集: {X_test.shape}")

# 简化模型
class SimpleLSTM(nn.Module):
    def __init__(self, input_dim, hidden_dim=32, output_dim=25):
        super(SimpleLSTM, self).__init__()
        self.lstm = nn.LSTM(input_dim, hidden_dim, batch_first=True)
        self.fc = nn.Linear(hidden_dim, output_dim)
    
    def forward(self, x):
        lstm_out, _ = self.lstm(x)
        last_output = lstm_out[:, -1, :]
        output = self.fc(last_output)
        return output

# 训练
model = SimpleLSTM(input_dim=X_train.shape[2], hidden_dim=32, output_dim=25)
criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

X_train_tensor = torch.FloatTensor(X_train)
y_train_tensor = torch.FloatTensor(y_train)
X_test_tensor = torch.FloatTensor(X_test)
y_test_tensor = torch.FloatTensor(y_test)

# 快速训练10轮
for epoch in range(10):
    model.train()
    optimizer.zero_grad()
    outputs = model(X_train_tensor)
    loss = criterion(outputs, y_train_tensor)
    loss.backward()
    optimizer.step()
    
    if (epoch + 1) % 2 == 0:
        model.eval()
        with torch.no_grad():
            val_outputs = model(X_test_tensor)
            val_loss = criterion(val_outputs, y_test_tensor).item()
        print(f"Epoch {epoch+1}, Train Loss: {loss.item():.6f}, Val Loss: {val_loss:.6f}")

# 预测
model.eval()
with torch.no_grad():
    y_pred = model(X_test_tensor).numpy()

# 反标准化
age_means = data['age_means']
age_stds = data['age_stds']

y_pred_original = np.zeros_like(y_pred)
y_test_original = np.zeros_like(y_test)

for i, age in enumerate(ages):
    y_pred_original[:, i] = y_pred[:, i] * age_stds[age] + age_means[age]
    y_test_original[:, i] = y_test[:, i] * age_stds[age] + age_means[age]

# 计算MAPE
def calculate_mape(true, pred):
    mask = true != 0
    if np.sum(mask) == 0:
        return np.nan
    return np.mean(np.abs((true[mask] - pred[mask]) / true[mask])) * 100

mape_overall = calculate_mape(y_test_original, y_pred_original)
print(f"简化LSTM测试期整体MAPE: {mape_overall:.2f}%")

# 保存简化结果
import os
os.makedirs('results', exist_ok=True)

# 生成预测（2024-2053）
forecast_years = list(range(2024, 2054))
n_forecast = len(forecast_years)

# 简单外推：使用最后8年数据递归预测
last_sequence = ln_mx_standardized.loc[all_years[-window_length:], ages].values
macro_last = macro_standardized.loc[all_years[-1], ['gdp_g', 'old_r', 'health_r', 'covid_d']].values
macro_last[-1] = 0  # covid_d=0

mx_forecast = []
current_seq = last_sequence.copy()

for year in forecast_years:
    # 构造输入
    seq_features = []
    for i in range(window_length):
        if i < window_length - 1:
            age_features = current_seq[i]
        else:
            age_features = current_seq[-1]
        features = np.concatenate([age_features, macro_last])
        seq_features.append(features)
    
    seq_array = np.array(seq_features).reshape(1, window_length, -1)
    seq_tensor = torch.FloatTensor(seq_array)
    
    with torch.no_grad():
        pred_standardized = model(seq_tensor).numpy()[0]
    
    # 反标准化
    pred_original = np.array([pred_standardized[i] * age_stds[age] + age_means[age] for i, age in enumerate(ages)])
    mx_forecast.append(np.exp(pred_original))
    
    # 更新序列
    current_seq = np.vstack([current_seq[1:], pred_standardized])

mx_forecast = np.array(mx_forecast)

# 保存结果
lstm_results = {
    'mx_forecast': mx_forecast,
    'forecast_years': forecast_years,
    'mape_overall': mape_overall,
    'y_pred_original': y_pred_original,
    'y_test_original': y_test_original
}

with open('results/lstm_results.pkl', 'wb') as f:
    pickle.dump(lstm_results, f)

print(f"简化LSTM预测完成，保存至 results/lstm_results.pkl")
print(f"预测形状: {mx_forecast.shape}")