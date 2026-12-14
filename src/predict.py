"""
Logika prediksi yang dipakai aplikasi (dipisah dari tampilan supaya mudah dites).
"""
from pathlib import Path
import sys
import joblib
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from features import build_features, LABELS

ROOT = Path(__file__).resolve().parents[1]

NAMA_FITUR = {  # untuk penjelasan yang mudah dibaca
    "pm10": "PM10", "pm25": "PM2.5", "so2": "SO₂", "co": "CO", "o3": "O₃", "no2": "NO₂",
    "max": "ISPU maksimum",
}

REKOMENDASI = {
    "Sehat": [
        "Kegiatan olahraga dan upacara di luar ruangan aman dilakukan.",
        "Tetap pantau kondisi siswa yang punya asma atau gangguan pernapasan.",
    ],
    "Tidak Sehat": [
        "Pindahkan pelajaran olahraga dan kegiatan fisik ke dalam ruangan.",
        "Tunda atau persingkat upacara dan kegiatan luar ruangan.",
        "Anjurkan siswa memakai masker saat perjalanan ke/dari sekolah.",
        "Siswa dengan asma/gangguan pernapasan sebaiknya menyiapkan obatnya dan menghindari aktivitas di luar.",
        "Tutup jendela kelas yang menghadap jalan raya pada jam sibuk.",
    ],
}


def load_artifacts():
    return joblib.load(ROOT / "models" / "model.joblib")


def load_data():
    return pd.read_csv(ROOT / "data" / "processed" / "ispu_clean.csv", parse_dates=["tanggal"])


def all_features(df, art):
    feats = build_features(df, art["pollutants"])
    for c in art["features"]:
        if c not in feats.columns:
            feats[c] = 0
    return feats


def predict_for(feats, art, stasiun, tanggal):
    """Prediksi kategori BESOK berdasarkan data stasiun pada 'tanggal' (dianggap 'hari ini')."""
    col = f"st_{stasiun}"
    row = feats[(feats["tanggal"] == pd.Timestamp(tanggal)) & (feats.get(col, 0) == 1)]
    if row.empty:
        return None
    X = row[art["features"]]
    proba = art["model"].predict_proba(X)[0]
    idx = int(proba.argmax())
    actual = row["kategori_besok"].iloc[0]
    return {
        "label": LABELS[idx],
        "prob_tidak_sehat": float(proba[1]),
        "keyakinan": float(proba[idx]),
        "kategori_besok_aktual": None if pd.isna(actual) else actual,
        "row": row.iloc[0],
    }


def explain(row, art, top_n=3):
    """
    Penjelasan sederhana: ambil fitur polutan yang paling berpengaruh secara umum,
    lalu bandingkan nilainya hari ini dengan nilai tengah (median) data latih.
    """
    imp = pd.Series(art["importance"])
    imp = imp[[c for c in imp.index if c.split("_")[0] in NAMA_FITUR]].sort_values(ascending=False)
    out, seen = [], set()
    for feat in imp.index:
        pol = feat.split("_")[0]
        if pol in seen or "diff" in feat or pd.isna(row.get(feat)):
            continue
        seen.add(pol)
        val, med = float(row[feat]), float(art["train_medians"].get(feat, float("nan")))
        arah = "lebih tinggi" if val > med else "lebih rendah"
        if "mean" in feat:
            waktu = f"rata-rata {feat.split('mean')[1]} hari terakhir"
        else:
            lag = int(feat.split("lag")[1]) if "lag" in feat else 1
            waktu = "hari ini" if lag == 1 else f"{lag - 1} hari lalu"
        out.append(f"{NAMA_FITUR[pol]} ({waktu}) = {val:.0f}, {arah} dari biasanya ({med:.0f})")
        if len(out) == top_n:
            break
    return out


BULAN = ["Januari", "Februari", "Maret", "April", "Mei", "Juni", "Juli", "Agustus",
         "September", "Oktober", "November", "Desember"]


def tanggal_id(ts):
    """Format tanggal dalam bahasa Indonesia, mis. 1 Maret 2025."""
    ts = pd.Timestamp(ts)
    return f"{ts.day} {BULAN[ts.month - 1]} {ts.year}"
