# src/convert_to_5min.py
import pandas as pd
from pathlib import Path

# ORIGINAL path from your session (developer note)
ORIG = Path("data/energy_canonical_final_enhanced_1min.csv")
OUT = Path(__file__).parents[1] / "data" / "energy_canonical_5min.csv"

OUT.parent.mkdir(parents=True, exist_ok=True)

print("Loading original 1-minute dataset from:", ORIG)
df = pd.read_csv(ORIG, parse_dates=["timestamp"]).set_index("timestamp").sort_index()

print("Resampling to 5-minute frequency (mean + ffill)...")
df_5 = df.resample("2min").mean().ffill()

print("Saving 5-minute dataset to:", OUT)
df_5.to_csv(OUT)
print("Done. Rows:", len(df_5))
