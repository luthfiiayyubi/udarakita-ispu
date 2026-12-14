"""
HANYA UNTUK MENGETES KODE. Membuat data ISPU TIRUAN dengan format mirip dataset Kaggle.
JANGAN dipakai untuk laporan atau hasil apa pun.
"""
from pathlib import Path
import numpy as np
import pandas as pd

rng = np.random.default_rng(0)
dates = pd.date_range("2018-01-01", "2024-12-31", freq="D")
rows = []
for k, name in enumerate(["DKI1 (Bunderan HI)", "DKI2 (Kelapa Gading)", "DKI3 (Jagakarsa)",
                          "DKI4 (Lubang Buaya)", "DKI5 (Kebon Jeruk) Jakarta Barat"]):
    level = 60 + 10 * k
    state = level
    for d in dates:
        season = 25 * np.sin((d.dayofyear - 100) / 365 * 2 * np.pi)
        state = 0.75 * state + 0.25 * (level + season) + rng.normal(0, 12)
        pm10 = max(5, state + rng.normal(0, 8))
        pm25 = max(5, state * 1.3 + rng.normal(0, 10)) if d.year >= 2021 else np.nan
        vals = dict(pm10=pm10, pm25=pm25, so2=rng.uniform(10, 50), co=rng.uniform(5, 40),
                    o3=max(5, state * 0.8 + rng.normal(0, 15)), no2=rng.uniform(5, 40))
        mx = np.nanmax(list(vals.values()))
        cat = ("BAIK" if mx <= 50 else "SEDANG" if mx <= 100 else
               "TIDAK SEHAT" if mx <= 200 else "SANGAT TIDAK SEHAT")
        row = {"tanggal": d.strftime("%Y-%m-%d"), "stasiun": name, **{k_: round(v, 0) for k_, v in vals.items()},
               "max": round(mx, 0), "critical": max(vals, key=lambda x: -1 if np.isnan(vals[x]) else vals[x]).upper(),
               "categori": cat}
        if rng.random() < 0.03:
            row["pm10"] = "---"
        if rng.random() < 0.01:
            row["categori"] = "TIDAK ADA DATA"
        rows.append(row)

out = Path(__file__).resolve().parents[1] / "data" / "raw" / "FAKE_ispu_test.csv"
pd.DataFrame(rows).to_csv(out, index=False)
print("Data tiruan dibuat:", out, len(rows), "baris")
