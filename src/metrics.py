# src/metrics.py
import pandas as pd

def daily_summary(df, as_of_timestamp=None):
    if as_of_timestamp is None:
        as_of_timestamp = df.index.max()
    day_start = pd.Timestamp(as_of_timestamp.date())
    period = df.loc[day_start:as_of_timestamp]
    # sample duration in minutes (median)
    if len(period) > 1:
        minutes_per_sample = period.index.to_series().diff().median().total_seconds() / 60.0
    else:
        minutes_per_sample = 5.0
    hours_per_sample = minutes_per_sample / 60.0
    consumed_kwh = (period['power_consumed_kW'].fillna(0).sum() * hours_per_sample)
    exported_kwh = (period['power_exported_kW'].fillna(0).sum() * hours_per_sample)
    avg_power = period['power_consumed_kW'].mean() if len(period) else 0.0
    peak = period['power_consumed_kW'].max() if len(period) else 0.0
    return {
        "consumed_today_kWh": float(consumed_kwh),
        "exported_today_kWh": float(exported_kwh),
        "avg_power_kW": float(avg_power),
        "peak_power_kW": float(peak),
        "samples": int(len(period))
    }

def remaining_budget(consumed_kwh, budget_kwh):
    rem = max(0.0, budget_kwh - consumed_kwh)
    pct_used = (consumed_kwh / budget_kwh * 100.0) if budget_kwh > 0 else 0.0
    return {"budget_kWh": float(budget_kwh), "consumed_kWh": float(consumed_kwh), "remaining_kWh": float(rem), "pct_used": float(pct_used)}
def detect_anomalies(iso_model, residuals):
    """
    iso_model: fitted IsolationForest
    residuals: residuals array shape (n,1) or 1D
    returns boolean mask of anomalies (True = anomaly)
    """
    r = residuals.reshape(-1,1) if residuals.ndim == 1 else residuals
    preds = iso_model.predict(r)  # -1 anomaly, 1 normal
    return preds == -1
def add_anomaly_column(df, iso_model, residual_col='residual'):
    """
    Adds an 'anomaly' column to the DataFrame based on the residuals and the fitted IsolationForest model.
    """
    residuals = df[residual_col].values
    anomalies = detect_anomalies(iso_model, residuals)
    df = df.copy()
    df['anomaly'] = anomalies
    return df   
    
    