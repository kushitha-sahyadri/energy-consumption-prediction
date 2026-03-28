# src/serve_fastapi.py
import os
from pathlib import Path
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import joblib
import pandas as pd
from datetime import datetime, timedelta

from src.features import create_features_for_single, create_features, FEATURES
from src.metrics import daily_summary, remaining_budget

BASE = Path(__file__).parents[1]
MODEL_PATH = BASE / "models" / "final_model.joblib"
ANOM_PATH = BASE / "models" / "anomaly_model.joblib"
DATA_PATH = BASE / "data" / "energy_canonical_5min.csv"   # ⚠ Updated

app = FastAPI(title="Energy Forecast API")

MODEL = None
ANOM = None
MODEL_FEATURES = None


@app.get("/")
def root():
    return {"status": "ok", "message": "Energy Forecast API", "routes": ["/health", "/predict", "/predict_24h", "/summary", "/anomaly"]}


@app.on_event("startup")
def load_models():
    global MODEL, ANOM, MODEL_FEATURES
    if MODEL_PATH.exists():
        bundle = joblib.load(MODEL_PATH)
        MODEL = bundle["model"]
        MODEL_FEATURES = bundle["features"]
    if ANOM_PATH.exists():
        ANOM = joblib.load(ANOM_PATH)


class SingleInput(BaseModel):
    timestamp: str
    power_consumed_kW: float
    power_exported_kW: float = 0.0


@app.get("/health")
def health():
    return {"model_loaded": MODEL is not None, "anomaly_loaded": ANOM is not None}


@app.post("/predict")
def predict_single(payload: SingleInput):
    if MODEL is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    df = pd.read_csv(DATA_PATH, parse_dates=["timestamp"]).set_index("timestamp").sort_index()
    df = df.resample("2min").mean().ffill()   # ⚠ Updated
    last = df.tail(200)                        # more history for 2-min data
    ts = pd.to_datetime(payload.timestamp)

    feat = create_features_for_single(ts, last)
    pred = MODEL.predict([feat])[0]
    return {"timestamp": payload.timestamp, "prediction_kW": float(pred)}


@app.get("/predict_24h")
def predict_24h():
    if MODEL is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    df = pd.read_csv(DATA_PATH, parse_dates=["timestamp"]).set_index("timestamp").sort_index()
    df = df.resample("2min").mean().ffill()   # ⚠ Updated
    hist = df.tail(3000)
    last = hist.iloc[-1]

    current = {
        "power_consumed_kW": float(last["power_consumed_kW"]),
        "power_exported_kW": float(last.get("power_exported_kW", 0.0)),
        "hour": hist.index[-1].hour,
        "dow": hist.index[-1].dayofweek,
        "lag_1": float(last["power_consumed_kW"]),
        "lag_60": float(hist["power_consumed_kW"].iloc[-150]) if len(hist) >= 150 else float(last["power_consumed_kW"]),
        "rol_mean_60": float(hist["power_consumed_kW"].tail(150).mean())
    }

    model = MODEL
    preds, times = [], []
    steps = int(24 * 60 / 2)      # ⚠ 720 steps
    next_time = hist.index[-1]

    for _ in range(steps):
        next_time += timedelta(minutes=2)     # ⚠ 2-min step
        x = [current.get(f, 0.0) for f in MODEL_FEATURES]
        p = model.predict([x])[0]
        preds.append(float(p))
        times.append(next_time)

        current["power_consumed_kW"] = p
        current["lag_1"] = p
        current["rol_mean_60"] = (current["rol_mean_60"] * 149 + p) / 150
        current["lag_60"] = p

    forecast = [{"timestamp": t.isoformat(), "pred_kW": preds[i]} for i, t in enumerate(times)]
    return {"forecast": forecast}


@app.get("/summary")
def get_summary(budget_kwh: float = 250.0):
    df = pd.read_csv(DATA_PATH, parse_dates=["timestamp"]).set_index("timestamp").sort_index()
    df = df.resample("2min").mean().ffill()  # ⚠ Updated
    summary = daily_summary(df)
    budget = remaining_budget(summary["consumed_today_kWh"], budget_kwh)
    return {"summary": summary, "budget": budget}


@app.get("/anomaly")
def get_anomalies():
    if MODEL is None or ANOM is None:
        raise HTTPException(status_code=503, detail="Model or anomaly model not loaded")

    df = pd.read_csv(DATA_PATH, parse_dates=["timestamp"]).set_index("timestamp").sort_index()
    df = df.resample("2min").mean().ffill()  # ⚠ Updated

    X = create_features(df)
    preds = MODEL.predict(X)
    residuals = df.loc[X.index, "power_consumed_kW"] - preds

    iso = ANOM.get("iso") if isinstance(ANOM, dict) else ANOM
    flags = iso.predict(residuals.values.reshape(-1, 1))
    idxs = X.index[flags == -1]

    anomalies = [
        {"timestamp": ts.isoformat(),
         "actual_kW": float(df.loc[ts, "power_consumed_kW"]),
         "pred_kW": float(preds[i])}
        for i, ts in enumerate(X.index) if flags[i] == -1
    ]
    return {"anomalies": anomalies}
