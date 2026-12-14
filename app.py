"""
Aplikasi Streamlit: Prediksi Kualitas Udara (ISPU) Jakarta untuk Besok.
Jalankan:  streamlit run app.py
"""
import json
from pathlib import Path
import sys

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from predict import load_artifacts, load_data, all_features, predict_for, explain, REKOMENDASI, tanggal_id

st.set_page_config(page_title="UdaraKita - Prediksi ISPU Jakarta", page_icon="💨", layout="wide")

WARNA = {"Sehat": "#2e9d5b", "Tidak Sehat": "#d64545"}
NAMA_STASIUN = {"DKI1": "DKI1 - Bundaran HI", "DKI2": "DKI2 - Kelapa Gading", "DKI3": "DKI3 - Jagakarsa",
                "DKI4": "DKI4 - Lubang Buaya", "DKI5": "DKI5 - Kebon Jeruk"}


@st.cache_resource
def setup():
    art = load_artifacts()
    df = load_data()
    feats = all_features(df, art)
    return art, df, feats


art, df, feats = setup()

st.sidebar.title("💨 UdaraKita")
halaman = st.sidebar.radio("Menu", ["Prediksi Besok", "Tren Kualitas Udara", "Tentang Model"])
st.sidebar.caption("Prediksi kategori ISPU H+1 untuk membantu sekolah merencanakan kegiatan luar ruangan.")

# ------------------------------------------------------------------ Prediksi
if halaman == "Prediksi Besok":
    st.title("Prediksi Kualitas Udara Besok")
    c1, c2 = st.columns(2)
    stasiun_list = sorted(df["stasiun"].unique())
    stasiun = c1.selectbox("Stasiun pemantau", stasiun_list, format_func=lambda s: NAMA_STASIUN.get(s, s))
    tgl_tersedia = df[df["stasiun"] == stasiun]["tanggal"]
    tanggal = c2.date_input("Data 'hari ini' (tanggal acuan)", value=tgl_tersedia.max().date(),
                            min_value=tgl_tersedia.min().date(), max_value=tgl_tersedia.max().date())
    st.caption("Model memakai data polutan pada tanggal acuan dan beberapa hari sebelumnya "
               "untuk memprediksi kategori ISPU pada hari berikutnya.")

    hasil = predict_for(feats, art, stasiun, tanggal)
    if hasil is None:
        st.warning("Data untuk stasiun dan tanggal ini tidak tersedia. Pilih tanggal lain.")
    else:
        label = hasil["label"]
        besok = tanggal_id(pd.Timestamp(tanggal) + pd.Timedelta(days=1))
        st.markdown(
            f"<div style='padding:24px;border-radius:12px;background:{WARNA[label]};color:white'>"
            f"<div style='font-size:16px'>Prediksi untuk {besok}</div>"
            f"<div style='font-size:40px;font-weight:700'>{label.upper()}</div>"
            f"<div>Peluang tidak sehat: {hasil['prob_tidak_sehat']:.0%}</div></div>",
            unsafe_allow_html=True)
        if hasil["kategori_besok_aktual"]:
            st.info(f"Kategori sebenarnya pada {besok}: **{hasil['kategori_besok_aktual']}** "
                    "(tersedia karena tanggal ini sudah lewat).")

        k1, k2 = st.columns(2)
        with k1:
            st.subheader("🏫 Rekomendasi untuk sekolah")
            for r in REKOMENDASI[label]:
                st.markdown(f"- {r}")
        with k2:
            st.subheader("🔍 Kenapa prediksinya begini?")
            for e in explain(hasil["row"], art):
                st.markdown(f"- {e}")
            st.caption("Diambil dari fitur yang paling berpengaruh pada model, dibandingkan dengan "
                       "nilai biasanya di data latih. Ini penjelasan pendekatan, bukan sebab-akibat.")
        st.warning("Prediksi bisa salah. Untuk keputusan kesehatan, tetap cek informasi resmi "
                   "(ISPU KLHK / Dinas Lingkungan Hidup DKI).")

# ------------------------------------------------------------------ Tren
elif halaman == "Tren Kualitas Udara":
    st.title("Tren Kualitas Udara Jakarta")
    stasiun = st.multiselect("Stasiun", sorted(df["stasiun"].unique()), default=sorted(df["stasiun"].unique()))
    d = df[df["stasiun"].isin(stasiun)]
    bulanan = d.set_index("tanggal").groupby("stasiun")["max"].resample("MS").mean().unstack(0)
    st.subheader("Rata-rata ISPU maksimum per bulan")
    st.line_chart(bulanan)
    st.subheader("Rata-rata per bulan dalam setahun (pola musim)")
    st.bar_chart(d.groupby(d["tanggal"].dt.month)["max"].mean().rename("ISPU rata-rata"))
    st.subheader("Distribusi kategori")
    st.bar_chart(d["kategori"].value_counts())

# ------------------------------------------------------------------ Tentang
else:
    st.title("Tentang Model")
    m = json.loads((ROOT / "reports" / "metrics.json").read_text())
    st.markdown(f"""
**Model terpilih:** {m['model_terbaik']}
**Tugas:** klasifikasi biner, apakah ISPU **besok** masuk kategori *Sehat* (Baik/Sedang) atau *Tidak Sehat*.
**Data:** ISPU harian 5 stasiun DKI Jakarta (Satu Data Jakarta). Data uji dimulai {m['periode_uji_mulai']}
({m['n_test']} baris), data latih {m['n_train']} baris. Pembagian dilakukan **berdasarkan waktu**,
sehingga model diuji pada periode yang belum pernah dilihatnya.
""")
    st.subheader("Perbandingan model pada data uji")
    st.dataframe(pd.DataFrame(m["hasil"]).T.sort_values("f1_macro", ascending=False))
    c1, c2 = st.columns(2)
    c1.image(str(ROOT / "reports" / "confusion_matrix.png"))
    c2.image(str(ROOT / "reports" / "feature_importance.png"))
    st.subheader("Keterbatasan & etika")
    st.markdown("""
- Hanya 5 stasiun, jadi tidak semua wilayah Jakarta terwakili.
- Data PM2.5 baru tersedia beberapa tahun terakhir.
- Model belum memakai data cuaca, padahal hujan dan angin sangat memengaruhi polusi.
- Salah memprediksi "Sehat" saat udara sebenarnya tidak sehat lebih berisiko, jadi recall kelas *Tidak Sehat* diprioritaskan.
""")
