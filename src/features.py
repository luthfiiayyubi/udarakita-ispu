"""
Pembuatan fitur untuk prediksi kategori ISPU BESOK (H+1).
Dipakai bersama oleh train.py dan app.py supaya fiturnya selalu sama.
"""
import pandas as pd
import numpy as np

POLLUTANTS = ["pm10", "pm25", "so2", "co", "o3", "no2", "max"]
LAGS = [1, 2, 3, 7]          # lag1 = hari ini, lag2 = kemarin, dst.
ROLL = [3, 7]                # rata-rata bergerak 3 dan 7 hari

UNHEALTHY = {"TIDAK SEHAT", "SANGAT TIDAK SEHAT", "BERBAHAYA"}
LABELS = ["Sehat", "Tidak Sehat"]  # 0, 1


def to_binary(kategori: pd.Series) -> pd.Series:
    """BAIK/SEDANG -> 0 (Sehat); TIDAK SEHAT ke atas -> 1 (Tidak Sehat)."""
    return kategori.isin(UNHEALTHY).astype(int)


def build_features(df: pd.DataFrame, pollutants=None) -> pd.DataFrame:
    """
    df: data bersih (tanggal, stasiun, polutan, kategori).
    Mengembalikan DataFrame berisi fitur + kolom 'target' (kategori besok, 0/1).
    Baris yang target-nya tidak diketahui (hari terakhir) tetap disimpan dengan target NaN,
    supaya aplikasi bisa memprediksi besok dari data terbaru.
    """
    pollutants = pollutants or POLLUTANTS
    out = []
    for st, g in df.groupby("stasiun"):
        # Jadikan harian penuh supaya 'lag 1' benar-benar = 1 hari sebelumnya
        g = g.set_index("tanggal").sort_index()
        g = g[~g.index.duplicated()].asfreq("D")
        g["stasiun"] = st
        f = pd.DataFrame(index=g.index)
        f["stasiun"] = st
        for col in pollutants:
            s = g[col]
            for lag in LAGS:
                f[f"{col}_lag{lag}"] = s.shift(lag - 1)
            for w in ROLL:
                f[f"{col}_mean{w}"] = s.rolling(w, min_periods=max(1, w - 1)).mean()
            f[f"{col}_diff1"] = s - s.shift(1)          # naik/turun dari kemarin
        f["tidak_sehat_hari_ini"] = to_binary(g["kategori"]).where(g["kategori"].notna())
        f["bulan"] = f.index.month
        f["hari_dlm_minggu"] = f.index.dayofweek
        f["kemarau"] = f["bulan"].isin([5, 6, 7, 8, 9, 10]).astype(int)
        # Target = kategori BESOK
        besok = g["kategori"].shift(-1)
        f["target"] = to_binary(besok).where(besok.notna())
        f["kategori_besok"] = besok
        out.append(f)
    feats = pd.concat(out).reset_index().rename(columns={"index": "tanggal"})
    # Buang baris yang hari ini sama sekali tidak ada datanya
    feats = feats[feats[[f"{p}_lag1" for p in pollutants]].notna().any(axis=1)]
    feats = pd.get_dummies(feats, columns=["stasiun"], prefix="st", dtype=int)
    return feats


def feature_columns(feats: pd.DataFrame) -> list:
    return [c for c in feats.columns if c not in ("tanggal", "target", "kategori_besok")]
