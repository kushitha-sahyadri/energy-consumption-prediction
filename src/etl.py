# src/etl.py
import pandas as pd
from pathlib import Path

RAW = Path("../data/raw")
OUT = Path("../data/processed/energy_canonical_real.csv")

def run_etl(input_path: str = "../data/household_power_consumption.csv", out_path: str = str(OUT)):
    df = pd.read_csv(input_path, sep=',', low_memory=False)
    df['timestamp'] = pd.to_datetime(df['Date'] + ' ' + df['Time'], format='%d/%m/%Y %H:%M:%S', errors='coerce')
    df = df.dropna(subset=['timestamp'])
    # pick active power
    cand = None
    for c in df.columns:
        if 'global' in c.lower() and 'active' in c.lower():
            cand = c
            break
    if cand is None:
        raise ValueError("Global active power column not found")
    df = df[['timestamp', cand]].rename(columns={cand: 'power_consumed_kW'})
    df['power_consumed_kW'] = pd.to_numeric(df['power_consumed_kW'], errors='coerce')
    df = df.dropna(subset=['power_consumed_kW'])
    df = df.set_index('timestamp').sort_index().resample('1T').mean().ffill().reset_index()
    # add exported column default 0
    df['power_exported_kW'] = 0.0
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)
    print("Saved canonical:", out_path)

if __name__ == "__main__":
    run_etl()
