# src/anomaly_detection.py
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

def fit_anomaly_detector(residuals, contamination=0.01):
    """
    residuals: 1D numpy array or shape (n,1)
    """
    r = residuals.reshape(-1,1) if residuals.ndim == 1 else residuals
    iso = IsolationForest(contamination=contamination, random_state=42)
    iso.fit(r)
    return iso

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
