import pandas as pd
import numpy as np
import joblib
import os
from sklearn.preprocessing import MinMaxScaler
import xgboost as xgb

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
os.makedirs("xgboost_models", exist_ok=True)
joblib.dump(scaler, "xgboost_models/demand_scaler_xgb.pkl")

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
# 3. Train XGBoost model
# ======================
dtrain = xgb.DMatrix(X, label=y)

params = {
    "objective": "reg:squarederror",
    "eval_metric": "rmse",
    "eta": 0.05,
    "max_depth": 6,
    "subsample": 0.8,
    "colsample_bytree": 0.8
}

model = xgb.train(params, dtrain, num_boost_round=500)

# ======================
# 4. Save model
# ======================
model.save_model("xgboost_models/demand_forecast_xgb.json")
print("✅ Model trained and saved as 'xgboost_models/demand_forecast_xgb.json'")