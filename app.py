"""
UdaraKita: prakiraan kualitas udara (ISPU) Jakarta untuk besok.
Jalankan:  streamlit run app.py
"""
import datetime as dt
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from predict import load_artifacts, load_data, all_features, predict_for, tanggal_id, BULAN

st.set_page_config(page_title="UdaraKita", page_icon="🌫️", layout="centered",
                   initial_sidebar_state="collapsed")

WILAYAH = {
    "DKI1": ("Jakarta Pusat", "Bundaran HI"),
    "DKI2": ("Jakarta Utara", "Kelapa Gading"),
    "DKI3": ("Jakarta Selatan", "Jagakarsa"),
    "DKI4": ("Jakarta Timur", "Lubang Buaya"),
    "DKI5": ("Jakarta Barat", "Kebon Jeruk"),
}

# Kategori dan warna resmi ISPU (Permen LHK No. 14 Tahun 2020)
KATEGORI = [
    ("BAIK", "Baik", "0–50", "#2E9D4F", "Aman untuk semua orang."),
    ("SEDANG", "Sedang", "51–100", "#2F6FD0", "Masih aman. Orang yang sensitif sebaiknya tetap waspada."),
    ("TIDAK SEHAT", "Tidak sehat", "101–200", "#E5B700",
     "Mulai mengganggu kesehatan, terutama anak-anak, lansia, dan penderita asma."),
    ("SANGAT TIDAK SEHAT", "Sangat tidak sehat", "201–300", "#D63B3B", "Berisiko untuk semua orang."),
    ("BERBAHAYA", "Berbahaya", "301 ke atas", "#5B2A86", "Berbahaya bagi kesehatan semua orang."),
]
WARNA_KAT = {k[0]: k[3] for k in KATEGORI}
NAMA_KAT = {k[0]: k[1] for k in KATEGORI}
TIDAK_SEHAT = ["TIDAK SEHAT", "SANGAT TIDAK SEHAT", "BERBAHAYA"]

SARAN = {
    "Sehat": [
        "Olahraga dan upacara bisa tetap di luar ruangan.",
        "Jendela kelas boleh dibuka.",
        "Siswa yang punya asma tetap perlu diperhatikan seperti biasa.",
    ],
    "Tidak Sehat": [
        "Pindahkan pelajaran olahraga ke dalam ruangan.",
        "Persingkat upacara atau kegiatan lain di lapangan.",
        "Ingatkan siswa memakai masker di perjalanan.",
        "Minta siswa yang punya asma membawa obatnya.",
        "Tutup jendela kelas yang menghadap jalan raya.",
    ],
}

CONTOH = [
    ("DKI4", dt.date(2023, 6, 14)),
    ("DKI1", dt.date(2023, 8, 15)),
    ("DKI2", dt.date(2023, 12, 31)),
]

INK, MUTED, RULE = "#17262F", "#5E6F7A", "#D9E0E4"

st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;800&display=swap');
html, body, .stApp, .stMarkdown, p, li, label, button, input, [data-baseweb] {{
  font-family: 'Plus Jakarta Sans', system-ui, sans-serif !important; }}
.block-container {{ max-width: 760px; padding-top: 4rem; }}
[data-testid="stBaseButton-tertiary"] p {{ color: #22536E; text-decoration: underline;
  text-underline-offset: 3px; font-size: 14px; }}
#MainMenu, footer {{ visibility: hidden; }}
h1, h2, h3, h4, h5 {{ font-family: 'Plus Jakarta Sans', sans-serif !important; color: {INK}; letter-spacing: -0.01em; }}

.uk-mark {{ font-weight: 800; font-size: 26px; color: {INK}; letter-spacing: -0.02em; margin: 0; }}
.uk-mark span {{ display: inline-block; width: 12px; height: 12px; border-radius: 50%;
  background: #2E9D4F; box-shadow: 16px 0 0 #2F6FD0, 32px 0 0 #E5B700, 48px 0 0 #D63B3B;
  margin: 0 64px 3px 0; vertical-align: middle; }}
.uk-lead {{ color: {MUTED}; font-size: 16px; margin: 4px 0 8px; max-width: 34em; }}

.uk-forecast {{ border-left: 10px solid var(--c); padding: 6px 0 6px 22px; margin: 18px 0 10px; }}
.uk-forecast .when {{ color: {MUTED}; font-size: 15px; }}
.uk-forecast .say {{ font-size: 40px; line-height: 1.12; font-weight: 800; color: {INK};
  letter-spacing: -0.02em; margin: 6px 0 8px; max-width: 15em; }}
.uk-forecast .sub {{ font-size: 16px; color: {INK}; }}

.uk-bar {{ margin: 18px 0 6px; }}
.uk-bar .lbl {{ font-size: 15px; color: {INK}; }}
.uk-bar .track {{ position: relative; height: 10px; background: #E9EEF1; border-radius: 5px; margin-top: 8px; }}
.uk-bar .fill {{ position: absolute; left: 0; top: 0; bottom: 0; border-radius: 5px; background: var(--c); }}
.uk-bar .half {{ position: absolute; left: 50%; top: -4px; bottom: -4px; width: 2px; background: {INK}; }}
.uk-bar .note {{ font-size: 13px; color: {MUTED}; margin-top: 6px; }}

.uk-h {{ font-size: 18px; font-weight: 600; color: {INK}; margin: 30px 0 8px; padding-top: 18px;
  border-top: 1px solid {RULE}; }}
.uk-list {{ margin: 0; padding-left: 20px; color: {INK}; font-size: 16px; }}
.uk-list li {{ margin: 0 0 6px; }}
.uk-p {{ color: {INK}; font-size: 16px; margin: 0 0 8px; max-width: 38em; }}
.uk-small {{ color: {MUTED}; font-size: 13px; }}

.uk-key {{ display: flex; flex-wrap: wrap; gap: 6px 16px; font-size: 13px; color: {MUTED}; margin: 2px 0 6px; }}
.uk-key i {{ display: inline-block; width: 10px; height: 10px; border-radius: 2px; margin-right: 6px; }}

.uk-scale {{ width: 100%; border-collapse: collapse; font-size: 15px; color: {INK}; }}
.uk-scale td {{ padding: 8px 10px 8px 0; border-bottom: 1px solid {RULE}; vertical-align: top; }}
.uk-scale td:first-child {{ white-space: nowrap; font-weight: 600; }}
.uk-scale i {{ display: inline-block; width: 10px; height: 10px; border-radius: 2px; margin-right: 8px; }}

.uk-fact {{ display: flex; gap: 18px; padding: 10px 0; border-bottom: 1px solid {RULE}; color: {INK}; font-size: 16px; }}
.uk-fact b {{ min-width: 3.2em; font-size: 22px; font-weight: 800; }}
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def setup():
    art = load_artifacts()
    df = load_data()
    feats = all_features(df, art)
    return art, df, feats


art, df, feats = setup()
METRIK = json.loads((ROOT / "reports" / "metrics.json").read_text())


def nama_wilayah(kode):
    w, s = WILAYAH.get(kode, (kode, ""))
    return f"{w} ({s})"


def h(teks):
    st.markdown(f"<div class='uk-h'>{teks}</div>", unsafe_allow_html=True)


def tanggal_pendek(t):
    return f"{t.day} {BULAN[t.month - 1][:3]} {t.year}"


def alasan(stasiun, tanggal, row):
    med = art["train_medians"]
    out = []
    hari_ini = row.get("max_lag1")
    if pd.notna(hari_ini):
        arah = "di atas" if hari_ini > med["max_lag1"] else "di bawah"
        out.append(f"ISPU hari ini {hari_ini:.0f}, {arah} angka yang biasa terjadi (sekitar {med['max_lag1']:.0f}).")
    rata7 = row.get("max_mean7")
    if pd.notna(rata7):
        arah = "lebih kotor" if rata7 > med["max_mean7"] else "lebih bersih"
        out.append(f"Seminggu terakhir rata-ratanya {rata7:.0f}, jadi udara sedang {arah} dari biasanya.")
    bulan = pd.Timestamp(tanggal).month
    d = df[(df["stasiun"] == stasiun) & (df["tanggal"].dt.month == bulan)]
    if len(d):
        persen = d["kategori"].isin(TIDAK_SEHAT).mean()
        out.append(f"Selama ini, sekitar {persen:.0%} hari di bulan {BULAN[bulan - 1]} di wilayah ini "
                   f"udaranya tidak sehat.")
    return out


def gaya_sumbu(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(RULE)
    ax.tick_params(colors=MUTED, labelsize=8)


def grafik_14_hari(stasiun, tanggal):
    akhir = pd.Timestamp(tanggal)
    hari = pd.date_range(akhir - pd.Timedelta(days=13), akhir)
    d = df[df["stasiun"] == stasiun].drop_duplicates("tanggal").set_index("tanggal").reindex(hari)
    fig, ax = plt.subplots(figsize=(8, 2.9), dpi=150)
    fig.patch.set_alpha(0)
    ax.set_facecolor("none")
    for i, (_, r) in enumerate(d.iterrows()):
        if pd.isna(r["max"]):
            ax.text(i, 3, "kosong", ha="center", va="bottom", fontsize=7, color=MUTED, rotation=90)
            continue
        ax.bar(i, r["max"], width=0.7, color=WARNA_KAT.get(r["kategori"], "#9AA9B8"))
        ax.text(i, r["max"] + 2, f"{r['max']:.0f}", ha="center", va="bottom", fontsize=7.5, color=INK)
    ax.axhline(100, color=INK, linewidth=0.8, linestyle=(0, (3, 3)))
    ax.set_xticks(range(len(hari)))
    ax.set_xticklabels([f"{t.day}/{t.month}" for t in hari])
    top = d["max"].max() if d["max"].notna().any() else 0
    ax.set_ylim(0, max(125, top + 20))
    ax.set_xlim(-0.6, len(hari) - 0.4)
    gaya_sumbu(ax)
    ax.set_yticks([0, 50, 100])
    ax.set_yticklabels(["0", "50", "batas tidak sehat  100"])
    fig.tight_layout()
    return fig


def grafik_bulan(per_bulan):
    fig, ax = plt.subplots(figsize=(8, 2.9), dpi=150)
    fig.patch.set_alpha(0)
    ax.set_facecolor("none")
    warna = ["#C98F00" if m in (7, 8, 9, 10, 11) else "#B9C5CC" for m in per_bulan.index]
    ax.bar(range(12), per_bulan.values, width=0.7, color=warna)
    for i, v in enumerate(per_bulan.values):
        ax.text(i, v + 0.4, f"{v:.0f}%", ha="center", va="bottom", fontsize=7.5, color=INK)
    ax.set_xticks(range(12))
    ax.set_xticklabels([b[:3] for b in BULAN])
    ax.set_ylim(0, per_bulan.max() * 1.2)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    gaya_sumbu(ax)
    fig.tight_layout()
    return fig


def tampilkan(fig):
    st.pyplot(fig)
    plt.close(fig)


# ----------------------------------------------------------------- kepala
st.markdown("<p class='uk-mark'><span></span>UdaraKita</p>"
            "<p class='uk-lead'>Prakiraan kualitas udara Jakarta untuk besok, supaya sekolah bisa "
            "memutuskan dari sekarang apakah kegiatan di luar tetap jalan.</p>", unsafe_allow_html=True)

tab1, tab2, tab3 = st.tabs(["Prakiraan", "Pola sepanjang tahun", "Tentang model"])

# ----------------------------------------------------------------- prakiraan
with tab1:
    stasiun_list = sorted(df["stasiun"].unique())
    st.session_state.setdefault("wilayah", "DKI4")
    st.session_state.setdefault("tgl", dt.date(2023, 6, 14))

    def pakai_contoh(kode, tanggal):
        st.session_state["wilayah"] = kode
        st.session_state["tgl"] = tanggal

    c1, c2 = st.columns([3, 2])
    stasiun = c1.selectbox("Wilayah", stasiun_list, key="wilayah", format_func=nama_wilayah)
    tgl_ada = df[df["stasiun"] == stasiun]["tanggal"]
    tmin, tmax = tgl_ada.min().date(), tgl_ada.max().date()
    if not (tmin <= st.session_state["tgl"] <= tmax):
        st.session_state["tgl"] = tmax
    tanggal = c2.date_input("Hari ini", key="tgl", min_value=tmin, max_value=tmax, format="DD/MM/YYYY",
                            help="Data tersedia sampai 28 Februari 2025. Pilih tanggal mana pun untuk "
                                 "melihat prakiraan hari berikutnya.")

    st.markdown("<span class='uk-small'>Atau klik salah satu contoh:</span>", unsafe_allow_html=True)
    cc = st.columns(3)
    for col, (kode, tg) in zip(cc, CONTOH):
        teks = f"{WILAYAH[kode][0]}, {tanggal_pendek(tg)}"
        try:
            col.button(teks, type="tertiary", on_click=pakai_contoh, args=(kode, tg))
        except Exception:
            col.button(teks, on_click=pakai_contoh, args=(kode, tg))

    hasil = predict_for(feats, art, stasiun, tanggal)
    if hasil is None:
        st.warning("Tidak ada data untuk wilayah dan tanggal ini. Pilih tanggal lain.")
    else:
        label, p = hasil["label"], hasil["prob_tidak_sehat"]
        besok = pd.Timestamp(tanggal) + pd.Timedelta(days=1)
        w, s = WILAYAH[stasiun]
        warna = "#E5B700" if label == "Tidak Sehat" else "#2E9D4F"
        if label == "Tidak Sehat":
            kalimat = f"Besok, udara di {w} kemungkinan tidak sehat."
            sub = "Sebaiknya kegiatan fisik siswa dipindah ke dalam ruangan."
        else:
            kalimat = f"Besok, udara di {w} kemungkinan aman."
            sub = "Kegiatan di luar ruangan bisa berjalan seperti biasa."
        st.markdown(f"<div class='uk-forecast' style='--c:{warna}'>"
                    f"<div class='when'>{tanggal_id(besok)}, stasiun {s}</div>"
                    f"<div class='say'>{kalimat}</div><div class='sub'>{sub}</div></div>",
                    unsafe_allow_html=True)

        st.markdown(f"<div class='uk-bar' style='--c:{warna}'>"
                    f"<div class='lbl'>Peluang udara tidak sehat: <b>{p:.0%}</b></div>"
                    f"<div class='track'><div class='fill' style='width:{max(p * 100, 1):.1f}%'></div>"
                    f"<div class='half'></div></div>"
                    f"<div class='note'>Garis di tengah adalah 50%. Di atas itu, UdaraKita memberi peringatan.</div>"
                    f"</div>", unsafe_allow_html=True)

        aktual = hasil["kategori_besok_aktual"]
        if aktual:
            tepat = (label == "Sehat") == (aktual in ("BAIK", "SEDANG"))
            st.markdown(f"<p class='uk-p' style='margin-top:14px'>Kenyataannya, udara pada tanggal itu "
                        f"tercatat <b>{NAMA_KAT.get(aktual, aktual).lower()}</b>. "
                        f"{'Prakiraannya tepat.' if tepat else 'Prakiraannya meleset.'}</p>",
                        unsafe_allow_html=True)

        h("Yang bisa dilakukan sekolah")
        st.markdown("<ul class='uk-list'>" + "".join(f"<li>{t}</li>" for t in SARAN[label]) + "</ul>",
                    unsafe_allow_html=True)

        h("Kenapa prakiraannya begitu")
        st.markdown("<ul class='uk-list'>" + "".join(f"<li>{t}</li>" for t in alasan(stasiun, tanggal, hasil["row"]))
                    + "</ul>", unsafe_allow_html=True)

        h("Dua minggu terakhir")
        st.markdown("<div class='uk-key'>" + "".join(f"<span><i style='background:{k[3]}'></i>{k[1]}</span>"
                                                     for k in KATEGORI[:4]) + "</div>", unsafe_allow_html=True)
        tampilkan(grafik_14_hari(stasiun, tanggal))

    with st.expander("Apa itu ISPU?"):
        st.markdown(f"<p class='uk-p'>ISPU (Indeks Standar Pencemar Udara) adalah angka resmi pemerintah untuk "
                    f"mengukur kebersihan udara. Makin kecil angkanya, makin bersih udaranya.</p>"
                    f"<table class='uk-scale'>" + "".join(
                        f"<tr><td><i style='background:{k[3]}'></i>{k[1]}</td><td>{k[2]}</td><td>{k[4]}</td></tr>"
                        for k in KATEGORI) + "</table>"
                    f"<p class='uk-small' style='margin-top:10px'>UdaraKita menghitung Baik dan Sedang sebagai aman, "
                    f"dan Tidak sehat ke atas sebagai tidak sehat.</p>", unsafe_allow_html=True)

# ----------------------------------------------------------------- pola
with tab2:
    tidak_sehat = df["kategori"].isin(TIDAK_SEHAT)
    st.markdown(f"<p class='uk-p' style='margin-top:14px'>Dari 2010 sampai 2025, sekitar "
                f"<b>{tidak_sehat.mean() * 100:.0f} dari setiap 100 hari</b> udara Jakarta tercatat tidak sehat. "
                f"Tapi jumlahnya sangat bergantung pada bulan.</p>", unsafe_allow_html=True)

    h("Persentase hari tidak sehat per bulan")
    per_bulan = tidak_sehat.groupby(df["tanggal"].dt.month).mean() * 100
    tampilkan(grafik_bulan(per_bulan))
    st.markdown("<p class='uk-small'>Juli sampai November (kuning) adalah masa udara paling sering kotor. "
                "Desember sampai Februari, saat musim hujan, paling bersih.</p>", unsafe_allow_html=True)

    h("Per wilayah")
    per_w = (tidak_sehat.groupby(df["stasiun"]).mean() * 100).sort_values(ascending=False)
    st.markdown("".join(f"<div class='uk-fact'><b>{v:.0f}%</b><span>{nama_wilayah(k)}</span></div>"
                        for k, v in per_w.items()), unsafe_allow_html=True)
    st.markdown("<p class='uk-small' style='margin-top:8px'>Persentase hari tidak sehat di tiap stasiun.</p>",
                unsafe_allow_html=True)

    with st.expander("Grafik bulanan lengkap"):
        pilih = st.multiselect("Wilayah", stasiun_list, default=stasiun_list, format_func=nama_wilayah)
        d = df[df["stasiun"].isin(pilih)]
        if len(d):
            bulanan = d.set_index("tanggal").groupby("stasiun")["max"].resample("MS").mean().unstack(0)
            bulanan.columns = [WILAYAH[c][0] for c in bulanan.columns]
            st.line_chart(bulanan)
            st.caption("Rata-rata ISPU per bulan. Data 2022 tidak ada di dataset.")

# ----------------------------------------------------------------- tentang
with tab3:
    rf = METRIK["hasil"][METRIK["model_terbaik"]]
    base = METRIK["hasil"].get("Baseline (besok = hari ini)")

    h("Cara kerjanya")
    st.markdown("<p class='uk-p'>UdaraKita belajar dari catatan ISPU harian lima stasiun pemantau di Jakarta "
                "sejak 2010. Untuk menebak besok, ia melihat angka hari ini, rata-rata beberapa hari terakhir, "
                "dan bulan apa sekarang.</p>"
                "<p class='uk-p'>Modelnya Random Forest: 300 pohon keputusan yang masing-masing memberi tebakan. "
                "Tebakan yang paling banyak dipilih menjadi hasil akhirnya.</p>", unsafe_allow_html=True)

    h(f"Hasil uji pada {METRIK['n_test']:,} hari yang belum pernah dilihat model".replace(",", "."))
    st.markdown(
        f"<div class='uk-fact'><b>{rf['accuracy'] * 100:.0f}</b><span>dari 100 hari, prakiraannya benar.</span></div>"
        f"<div class='uk-fact'><b>{rf['recall_tidak_sehat'] * 100:.0f}</b><span>dari 100 hari yang ternyata tidak sehat, "
        f"sudah diperingatkan sehari sebelumnya.</span></div>"
        f"<div class='uk-fact'><b>{rf['precision_tidak_sehat'] * 100:.0f}</b><span>dari 100 peringatan, udaranya memang "
        f"tidak sehat.</span></div>", unsafe_allow_html=True)
    if base:
        st.markdown(
            f"<p class='uk-p' style='margin-top:14px'>Sebagai pembanding, menebak \"besok sama dengan hari ini\" "
            f"hanya menangkap {base['recall_tidak_sehat'] * 100:.0f} dari 100 hari tidak sehat, walaupun angka "
            f"benarnya lebih tinggi ({base['accuracy'] * 100:.0f}%). Itu terjadi karena sebagian besar hari di "
            f"Jakarta memang aman, jadi tebakan \"aman\" hampir selalu benar.</p>", unsafe_allow_html=True)

    h("Batasannya")
    st.markdown("<ul class='uk-list'>"
                "<li>Lonjakan mendadak, seperti malam tahun baru, sering tidak tertebak.</li>"
                "<li>Belum memakai data cuaca seperti hujan dan angin.</li>"
                "<li>Hanya lima stasiun, jadi tidak semua bagian Jakarta terwakili.</li>"
                "<li>Untuk keputusan kesehatan, tetap cek informasi resmi pemerintah.</li></ul>",
                unsafe_allow_html=True)

    with st.expander("Detail teknis"):
        tabel = pd.DataFrame(METRIK["hasil"]).T.sort_values("f1_macro", ascending=False)
        tabel.columns = ["Akurasi", "F1-macro", "Presisi (tidak sehat)", "Recall (tidak sehat)"]
        st.dataframe(tabel.style.format("{:.3f}"))
        g1, g2 = st.columns(2)
        g1.image(str(ROOT / "reports" / "confusion_matrix.png"), caption="Confusion matrix")
        g2.image(str(ROOT / "reports" / "feature_importance.png"), caption="Fitur paling berpengaruh")
        st.caption(f"Data latih {METRIK['n_train']:,} baris, data uji {METRIK['n_test']:,} baris. "
                   f"Data dibagi berdasarkan waktu, uji mulai {METRIK['periode_uji_mulai']}.".replace(",", "."))

st.markdown("<p class='uk-small' style='margin-top:40px'>Sumber data: ISPU DKI Jakarta, Satu Data Jakarta "
            "(melalui Kaggle). Prakiraan bisa salah.</p>", unsafe_allow_html=True)
