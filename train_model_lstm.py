import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense
import joblib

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
joblib.dump(scaler, "lstm/demand_scaler.pkl")

# ======================
# 2. Create sequences
# ======================
SEQ_LEN = 720  # use last 24 hours to predict next hour
X, y = [], []
for i in range(SEQ_LEN, len(demand_scaled)):
    X.append(demand_scaled[i-SEQ_LEN:i])
    y.append(demand_scaled[i])

X, y = np.array(X), np.array(y)

# ======================
# 3. Build model
# ======================
model = Sequential([
    LSTM(64, activation='relu', input_shape=(SEQ_LEN, 1)),
    Dense(1)
])

model.compile(optimizer='adam', loss='mse')

# ======================
# 4. Train
# ======================
model.fit(X, y, epochs=20, batch_size=32)

# ======================
# 5. Save model
# ======================
model.save("lstm/demand_forecast_model.keras")
print("Done Model trained and saved as 'demand_forecast_model.keras'")
