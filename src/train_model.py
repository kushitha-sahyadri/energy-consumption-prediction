# src/train_model.py
import os
from pathlib import Path
import joblib
import pandas as pd
import numpy as np

from sklearn.ensemble import RandomForestRegressor, IsolationForest
from sklearn.metrics import mean_absolute_error, mean_squared_error

from src.features import create_features, FEATURES

# CONFIG
BASE = Path(__file__).parents[1]
DATA_PATH = BASE / "data" / "energy_canonical_5min.csv"   # output of converter
MODELS_DIR = BASE / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)
MODEL_OUT = MODELS_DIR / "final_model.joblib"
ANOM_OUT = MODELS_DIR / "anomaly_model.joblib"

# Hyperparameters tuned for low RAM
N_ESTIMATORS = 80
MAX_DEPTH = 18
MIN_SAMPLES_LEAF = 3
COMPRESS_LEVEL = 3  # compress model on disk

# Forecast horizon: 1 hour ahead => 60 minutes / 5 = 12 samples
HORIZON_SAMPLES = 12

def load_data(path=DATA_PATH):
    print("Loading:", path)
    df = pd.read_csv(path, parse_dates=["timestamp"]).set_index("timestamp").sort_index()
    # ensure 5-minute frequency (already should be)
    df = df.resample("2min").mean().ffill()
    if 'power_exported_kW' not in df.columns:
        df['power_exported_kW'] = 0.0
    return df

def train_and_save():
    df = load_data()
    X = create_features(df)
    y = df['power_consumed_kW'].shift(-HORIZON_SAMPLES).reindex(X.index)
    mask = y.notna()
    X = X.loc[mask]
    y = y.loc[mask]

    n = len(X)
    train_end = int(n * 0.75)
    val_end = int(n * 0.9)

    X_train, y_train = X.iloc[:train_end], y.iloc[:train_end]
    X_val, y_val = X.iloc[train_end:val_end], y.iloc[train_end:val_end]
    X_test, y_test = X.iloc[val_end:], y.iloc[val_end:]

    print("Rows -> train:", len(X_train), "val:", len(X_val), "test:", len(X_test))

    model = RandomForestRegressor(
        n_estimators=N_ESTIMATORS,
        max_depth=MAX_DEPTH,
        min_samples_leaf=MIN_SAMPLES_LEAF,
        n_jobs=1,
        random_state=42
    )

    print("Training RandomForest (this may take several minutes)...")
    model.fit(X_train, y_train)

    pred_test = model.predict(X_test)
    mae = mean_absolute_error(y_test, pred_test)
    rmse = mean_squared_error(y_test, pred_test) ** 0.5
    print("TEST MAE:", mae, "RMSE:", rmse)

    # Save model bundle with features order
    bundle = {"model": model, "features": FEATURES}
    joblib.dump(bundle, MODEL_OUT, compress=COMPRESS_LEVEL)
    print("Saved model to", MODEL_OUT)

    # Anomaly model on residuals
    residuals = (y_train - model.predict(X_train)).values.reshape(-1, 1)
    iso = IsolationForest(contamination=0.01, random_state=42)
    iso.fit(residuals)
    joblib.dump({"iso": iso}, ANOM_OUT, compress=COMPRESS_LEVEL)
    print("Saved anomaly model to", ANOM_OUT)

if __name__ == "__main__":
    train_and_save()
