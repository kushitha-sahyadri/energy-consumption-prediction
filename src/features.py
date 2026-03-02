# src/features.py
import pandas as pd

# Feature order MUST match the model's saved 'features' list:
FEATURES = ['power_consumed_kW', 'power_exported_kW', 'hour', 'dow', 'lag_1', 'lag_60', 'rol_mean_60']

def create_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Given a DataFrame indexed by timestamp with at least:
      - power_consumed_kW
      - power_exported_kW
    returns a DataFrame of features (with the exact column order in FEATURES)
    for training/prediction on 5-minute resampled data.
    """
    X = pd.DataFrame(index=df.index)
    X['power_consumed_kW'] = df['power_consumed_kW']
    X['power_exported_kW'] = df.get('power_exported_kW', 0.0)

    # time features (5-minute cadence)
    X['hour'] = X.index.hour
    X['dow'] = X.index.dayofweek

    # lags: lag_1 -> previous 5-min sample
    X['lag_1'] = X['power_consumed_kW'].shift(1)
    # lag_60 -> previous 60 samples (60 * 5 minutes = 300 minutes = 5 hours)
    X['lag_60'] = X['power_consumed_kW'].shift(120)
    # rolling mean over last 60 samples (i.e., last 5 hours), shift by 1 to avoid leakage
    X['rol_mean_60'] = X['power_consumed_kW'].rolling(window=120, min_periods=1).mean().shift(1)

    # drop rows with NA (due to shifts)
    X = X.dropna()
    # ensure column order
    X = X[FEATURES]
    return X

def create_features_for_single(ts, last_df):
    """
    Build a single-row feature dict for a timestamp ts using history last_df (indexed)
    last_df should contain at least the latest rows to compute lags/rolling means.
    Returns a list of feature values in the same order as FEATURES.
    """
    # assume last_df is sorted and includes the latest timestamp before ts
    last = last_df.copy().sort_index()
    # use last known consumed/exported
    last_consumed = float(last['power_consumed_kW'].iloc[-1])
    last_exported = float(last['power_exported_kW'].iloc[-1]) if 'power_exported_kW' in last.columns else 0.0

    hour = ts.hour
    dow = ts.dayofweek

    # lag_1 = last sample
    lag_1 = last_consumed
    # lag_60: if available in last_df (60 samples back)
    if len(last) >= 60:
        lag_60 = float(last['power_consumed_kW'].iloc[-60])
    else:
        lag_60 = last_consumed

    # rol_mean_60: rolling mean of last up-to-60 samples
    rol_mean_60 = float(last['power_consumed_kW'].tail(60).mean())

    row = [
        last_consumed,
        last_exported,
        hour,
        dow,
        lag_1,
        lag_60,
        rol_mean_60
    ]
    return row
