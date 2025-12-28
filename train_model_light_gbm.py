import pandas as pd
import numpy as np
import joblib
import lightgbm as lgb
from sklearn.preprocessing import MinMaxScaler

# ======================
# 1. Load and preprocess
# ======================
df = pd.read_csv("merged_aeci_power_data.csv")
df.columns = df.columns.str.lower()

# Handle mixed datetime formats
try:
    df['datetime'] = pd.to_datetime(df['datetime'], format='mixed')
except TypeError:
    df['datetime'] = pd.to_datetime(df['datetime'], errors='coerce', infer_datetime_format=True)

df = df.dropna(subset=['datetime', 'demand(mw)'])
df = df.sort_values('datetime')

# Use only demand for training
demand_values = df['demand(mw)'].values.reshape(-1, 1)

# Scale
scaler = MinMaxScaler()
demand_scaled = scaler.fit_transform(demand_values)

# Save scaler
joblib.dump(scaler, "light_gbm/demand_scaler_light_gbm.pkl")

# ======================
# 2. Create lag features
# ======================
SEQ_LEN = 24  # use last 24 hours as features
X, y = [], []
for i in range(SEQ_LEN, len(demand_scaled)):
    X.append(demand_scaled[i-SEQ_LEN:i, 0])  # last 24 values
    y.append(demand_scaled[i, 0])            # next value

X, y = np.array(X), np.array(y)

# ======================
# 3. Train LightGBM model
# ======================
train_data = lgb.Dataset(X, label=y)

params = {
    "objective": "regression",
    "metric": "mse",
    "boosting_type": "gbdt",
    "learning_rate": 0.05,
    "num_leaves": 31,
    "verbose": -1
}

model = lgb.train(params, train_data, num_boost_round=500)

# ======================
# 4. Save model
# ======================
model.save_model("light_gbm/demand_forecast_light_gbm_model.txt")
print("Done Model trained and saved as 'demand_forecast_light_gbm_model.txt'")
