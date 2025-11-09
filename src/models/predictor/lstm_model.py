import pandas as pd
import numpy as np
import os
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping

DATA_PATH = "data/processed/sector_data.csv"
MODEL_OUT = "models/lstm_traffic_predictor.h5"

def load_data(path=DATA_PATH):
    """Load preprocessed sector data."""
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} not found.")
    df = pd.read_csv(path)
    print(f"✅ Loaded {len(df)} records.")
    df = df.sort_values("timestamp")
    df = df.fillna(0)
    return df

def prepare_sequences(df, feature="flight_count", lookback=10):
    """Prepare time-series sequences for LSTM."""
    scaler = MinMaxScaler()
    scaled = scaler.fit_transform(df[[feature]])
    X, y = [], []
    for i in range(len(scaled) - lookback):
        X.append(scaled[i:i+lookback])
        y.append(scaled[i+lookback])
    X, y = np.array(X), np.array(y)
    print(f"✅ Created {X.shape[0]} samples of shape {X.shape[1:]}.")
    return X, y, scaler

def build_lstm_model(input_shape):
    """Build an LSTM network for traffic prediction."""
    model = Sequential([
        LSTM(64, return_sequences=True, input_shape=input_shape),
        Dropout(0.2),
        LSTM(32),
        Dense(1, activation='linear')
    ])
    model.compile(optimizer="adam", loss="mse")
    return model

if __name__ == "__main__":
    os.makedirs(os.path.dirname(MODEL_OUT), exist_ok=True)
    df = load_data()
    X, y, scaler = prepare_sequences(df)
    model = build_lstm_model((X.shape[1], X.shape[2]))
    
    print("🚀 Training model...")
    es = EarlyStopping(monitor='loss', patience=5, restore_best_weights=True)
    history = model.fit(X, y, epochs=20, batch_size=16, verbose=1, callbacks=[es])
    
    model.save(MODEL_OUT)
    print(f"✅ Model saved to {MODEL_OUT}")
