"""
Langkah 1: Membersihkan data ISPU DKI Jakarta.

Cara pakai:
    python src/prepare_data.py

Taruh semua file CSV ISPU (dari Kaggle atau Satu Data Jakarta) di folder data/raw/.
Hasil: data/processed/ispu_clean.csv
"""
from pathlib import Path
import re
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "processed" / "ispu_clean.csv"

# Nama kolom di tiap sumber data berbeda-beda, jadi diseragamkan di sini.
COLUMN_MAP = {
    "tanggal": "tanggal", "date": "tanggal",
    "stasiun": "stasiun", "lokasi_spku": "stasiun", "station": "stasiun",
    "pm10": "pm10", "pm_10": "pm10", "pm_sepuluh": "pm10",
    "pm25": "pm25", "pm_25": "pm25", "pm2_5": "pm25", "pm_duakomalima": "pm25",
    "so2": "so2", "sulfur_dioksida": "so2",
    "co": "co", "karbon_monoksida": "co",
    "o3": "o3", "ozon": "o3",
    "no2": "no2", "nitrogen_dioksida": "no2",
    "max": "max", "max_": "max",
    "critical": "critical", "parameter_pencemar_kritis": "critical",
    "categori": "kategori", "category": "kategori", "kategori": "kategori",
}
POLLUTANTS = ["pm10", "pm25", "so2", "co", "o3", "no2"]
VALID_CATEGORIES = ["BAIK", "SEDANG", "TIDAK SEHAT", "SANGAT TIDAK SEHAT", "BERBAHAYA"]


def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    clean = {}
    for c in df.columns:
        key = re.sub(r"[^a-z0-9]+", "_", str(c).strip().lower()).strip("_")
        clean[c] = COLUMN_MAP.get(key, key)
    df = df.rename(columns=clean)
    return df.loc[:, ~df.columns.duplicated()]


def normalize_station(s: str) -> str:
    """'DKI1 (Bunderan HI)' / 'DKI 1' / 'dki1' -> 'DKI1'."""
    s = str(s).upper()
    m = re.search(r"DKI\s*(\d)", s)
    return f"DKI{m.group(1)}" if m else s.strip()


def load_raw() -> pd.DataFrame:
    files = sorted(RAW.glob("*.csv"))
    if not files:
        raise SystemExit(f"Tidak ada file CSV di {RAW}. Taruh dataset ISPU di sana dulu.")
    frames = []
    for f in files:
        df = pd.read_csv(f, low_memory=False)
        df = normalize_columns(df)
        df["sumber_file"] = f.name
        frames.append(df)
        print(f"  dibaca: {f.name} ({len(df)} baris)")
    return pd.concat(frames, ignore_index=True)


def clean(df: pd.DataFrame) -> pd.DataFrame:
    n0 = len(df)
    df["tanggal"] = pd.to_datetime(df["tanggal"], errors="coerce", dayfirst=False)
    df["stasiun"] = df["stasiun"].map(normalize_station)
    for col in POLLUTANTS + ["max"]:
        if col not in df.columns:
            df[col] = np.nan
        # '---', '', teks -> NaN ; angka 0 atau negatif dianggap tidak terukur
        df[col] = pd.to_numeric(df[col], errors="coerce")
        df.loc[df[col] <= 0, col] = np.nan

    df["kategori"] = df["kategori"].astype(str).str.upper().str.strip()
    df = df[df["kategori"].isin(VALID_CATEGORIES)]
    df = df.dropna(subset=["tanggal"])
    df = df[df["stasiun"].str.match(r"DKI\d")]

    # Kalau satu stasiun punya dua baris di tanggal yang sama, ambil yang pertama.
    df = df.sort_values(["stasiun", "tanggal"]).drop_duplicates(["stasiun", "tanggal"])

    # Hitung ulang 'max' bila kosong (max = sub-indeks tertinggi)
    df["max"] = df["max"].fillna(df[POLLUTANTS].max(axis=1))

    keep = ["tanggal", "stasiun"] + POLLUTANTS + ["max", "critical", "kategori"]
    df = df[[c for c in keep if c in df.columns]].reset_index(drop=True)
    print(f"  baris awal: {n0} -> setelah dibersihkan: {len(df)}")
    return df


def summary(df: pd.DataFrame) -> None:
    print("\nRentang tanggal:", df["tanggal"].min().date(), "s/d", df["tanggal"].max().date())
    print("\nJumlah baris per stasiun:\n", df["stasiun"].value_counts().sort_index().to_string())
    print("\nDistribusi kategori:\n", df["kategori"].value_counts().to_string())
    print("\nPersentase data kosong per polutan:")
    print((df[POLLUTANTS].isna().mean() * 100).round(1).to_string())


if __name__ == "__main__":
    print("Membaca data mentah...")
    data = clean(load_raw())
    OUT.parent.mkdir(parents=True, exist_ok=True)
    data.to_csv(OUT, index=False)
    summary(data)
    print(f"\nTersimpan: {OUT}")
