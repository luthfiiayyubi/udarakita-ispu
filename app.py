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

st.set_page_config(page_title="UdaraKita", page_icon="🌤️", layout="centered",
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
.block-container {{ max-width: 780px; padding-top: 4rem; }}
#MainMenu, footer {{ visibility: hidden; }}

.uk-mark {{ font-weight: 800; font-size: 30px !important; color: {INK}; letter-spacing: -0.02em; margin: 0; }}
.uk-mark span {{ display: inline-block; width: 12px; height: 12px; border-radius: 50%;
  background: #2E9D4F; box-shadow: 16px 0 0 #2F6FD0, 32px 0 0 #E5B700, 48px 0 0 #D63B3B;
  margin: 0 66px 4px 0; vertical-align: middle; }}
.uk-lead {{ color: {MUTED}; font-size: 16px; margin: 6px 0 14px; max-width: 34em; }}

.stTabs [role="tablist"] {{ gap: 4px; background: #E6ECF0; padding: 5px; border-radius: 999px;
  width: fit-content; height: auto; }}
.stTabs [role="tab"] {{ height: auto; padding: 8px 18px; border-radius: 999px; background: transparent; }}
.stTabs [role="tab"] p {{ font-size: 14px; font-weight: 600; color: {MUTED}; }}
.stTabs [role="tab"][aria-selected="true"] {{ background: #FFFFFF; box-shadow: 0 1px 3px rgba(23,38,47,.15); }}
.stTabs [role="tab"][aria-selected="true"] p {{ color: {INK}; }}
.stTabs .react-aria-SelectionIndicator, .stTabs [data-baseweb="tab-highlight"],
.stTabs [data-baseweb="tab-border"] {{ display: none; }}

[data-testid="stBaseButton-tertiary"] p {{ color: #22536E; text-decoration: underline;
  text-underline-offset: 3px; font-size: 14px; }}

.uk-sky {{ position: relative; overflow: hidden; border-radius: 22px; margin: 18px 0 16px;
  background: linear-gradient(180deg, var(--s1) 0%, var(--s2) 100%); color: {INK}; }}
.uk-sky .sun {{ position: absolute; right: 44px; top: 30px; width: 78px; height: 78px; border-radius: 50%;
  background: var(--sun); box-shadow: 0 0 0 14px var(--glow); }}
.uk-sky .haze {{ position: absolute; inset: 0; background: linear-gradient(180deg, rgba(214,196,140,0) 20%,
  rgba(214,196,140,var(--h)) 75%); pointer-events: none; }}
.uk-sky .txt {{ position: relative; padding: 28px 30px 0; max-width: 34em; }}
.uk-sky .when {{ font-size: 14px; font-weight: 600; opacity: .75; }}
.uk-sky .say {{ font-size: 38px; line-height: 1.12; font-weight: 800; letter-spacing: -0.02em; margin: 8px 0 8px; max-width: 13em; }}
.uk-sky .sub {{ font-size: 16px; }}
.uk-sky svg {{ display: block; width: 100%; height: auto; margin-top: 4px; position: relative; }}
.uk-sky .meter {{ position: relative; background: rgba(255,255,255,.88); margin: -2px 0 0; padding: 14px 30px 16px; }}
.uk-sky .meter .lbl {{ font-size: 15px; }}
.uk-sky .track {{ position: relative; height: 10px; background: #E3E9ED; border-radius: 5px; margin-top: 8px; }}
.uk-sky .fill {{ position: absolute; left: 0; top: 0; bottom: 0; border-radius: 5px; background: var(--c); }}
.uk-sky .half {{ position: absolute; left: 50%; top: -4px; bottom: -4px; width: 2px; background: {INK}; }}
.uk-sky .note {{ font-size: 12.5px; color: {MUTED}; margin-top: 6px; }}

[class*="st-key-ukpanel"], [data-testid="stVerticalBlockBorderWrapper"] {{ background: #FFFFFF;
  border-radius: 18px !important; border-color: #E1E8EC !important; padding: 20px 24px; }}
.uk-sec {{ background: #FFFFFF; border: 1px solid #E1E8EC; border-radius: 18px; padding: 20px 24px; margin: 0 0 14px; }}
.uk-sec h3 {{ font-size: 17px !important; font-weight: 700; color: {INK}; margin: 0 0 12px; padding: 0; }}
.uk-check {{ list-style: none; margin: 0; padding: 0; }}
.uk-check li {{ position: relative; padding: 0 0 8px 28px; color: {INK}; font-size: 15.5px; }}
.uk-check li::before {{ content: ""; position: absolute; left: 0; top: 4px; width: 16px; height: 16px; border-radius: 50%;
  background: var(--c); }}
.uk-check li::after {{ content: ""; position: absolute; left: 5px; top: 7px; width: 5px; height: 8px;
  border: solid #fff; border-width: 0 2px 2px 0; transform: rotate(45deg); }}
.uk-row {{ display: flex; gap: 16px; align-items: baseline; padding: 10px 0; border-top: 1px solid #EDF1F3; color: {INK}; font-size: 15.5px; }}
.uk-sec h3 + .uk-row {{ border-top: 0; padding-top: 0; }}
.uk-row b {{ min-width: 2.8em; font-size: 24px; font-weight: 800; color: #22536E; }}
.uk-p {{ color: {INK}; font-size: 15.5px; margin: 0 0 8px; max-width: 40em; }}
.uk-small, p.uk-small {{ color: {MUTED}; font-size: 13px !important; }}
.uk-result {{ display: inline-block; font-size: 14px; font-weight: 600; padding: 6px 12px; border-radius: 999px;
  background: var(--bg); color: {INK}; margin: 0 0 14px; }}

.uk-key {{ display: flex; flex-wrap: wrap; gap: 6px 16px; font-size: 13px; color: {MUTED}; margin: 0 0 4px; }}
.uk-key i {{ display: inline-block; width: 10px; height: 10px; border-radius: 2px; margin-right: 6px; }}
.uk-scale {{ width: 100%; border-collapse: collapse; font-size: 14.5px; color: {INK}; }}
.uk-scale td {{ padding: 8px 10px 8px 0; border-bottom: 1px solid {RULE}; vertical-align: top; }}
.uk-scale td:first-child {{ white-space: nowrap; font-weight: 600; }}
.uk-scale i {{ display: inline-block; width: 10px; height: 10px; border-radius: 2px; margin-right: 8px; }}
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


def tanggal_pendek(t):
    return f"{t.day} {BULAN[t.month - 1][:3]} {t.year}"


def panel(judul, isi):
    st.markdown(f"<div class='uk-sec'><h3>{judul}</h3>{isi}</div>", unsafe_allow_html=True)


def baris(items):
    return "".join(f"<div class='uk-row'><b>{a}</b><span>{b}</span></div>" for a, b in items)


def skyline(warna):
    """Siluet kota Jakarta sederhana dengan Monas di tengah."""
    gedung = [(0, 70), (38, 52), (70, 84), (112, 40), (140, 66), (176, 92), (214, 58), (246, 74),
              (286, 46), (420, 60), (452, 88), (494, 50), (528, 72), (566, 96), (606, 56), (640, 78),
              (680, 48), (712, 68)]
    lebar = [34, 28, 38, 24, 32, 34, 28, 36, 30, 28, 38, 30, 34, 36, 30, 36, 28, 48]
    r = "".join(f"<rect x='{x}' y='{120 - t}' width='{w}' height='{t}'/>" for (x, t), w in zip(gedung, lebar))
    jendela = "".join(f"<rect x='{x + 6}' y='{126 - t + k * 14}' width='4' height='6' opacity='.35' fill='#fff'/>"
                      for (x, t) in gedung[::2] for k in range(1, max(1, t // 14) - 1))
    monas = ("<rect x='350' y='108' width='60' height='12'/>"
             "<polygon points='372,108 388,108 384,34 376,34'/>"
             "<rect x='368' y='28' width='24' height='7' rx='2'/>"
             "<path d='M380 6 C388 14 388 22 380 28 C372 22 372 14 380 6 Z' fill='#E5B700'/>")
    return (f"<svg viewBox='0 0 760 120' preserveAspectRatio='xMidYMax slice' aria-hidden='true'>"
            f"<g fill='{warna}'>{r}{monas}</g>{jendela}</svg>")


def html_langit(label, p, kapan, kalimat, sub):
    if label == "Tidak Sehat":
        v = dict(s1="#D9CFA9", s2="#EFE8CF", sun="#F4E6B8", glow="rgba(244,230,184,.45)", h=".55",
                 kota="#6E6650", c="#E5B700")
    else:
        v = dict(s1="#86C8F0", s2="#DDF0FB", sun="#FFD54A", glow="rgba(255,213,74,.28)", h="0",
                 kota="#2C5D7C", c="#2E9D4F")
    return (f"<div class='uk-sky' style='--s1:{v['s1']};--s2:{v['s2']};--sun:{v['sun']};--glow:{v['glow']};"
            f"--h:{v['h']};--c:{v['c']}'>"
            f"<div class='sun'></div><div class='haze'></div>"
            f"<div class='txt'><div class='when'>{kapan}</div><div class='say'>{kalimat}</div>"
            f"<div class='sub'>{sub}</div></div>{skyline(v['kota'])}"
            f"<div class='meter'><div class='lbl'>Peluang udara tidak sehat: <b>{p:.0%}</b></div>"
            f"<div class='track'><div class='fill' style='width:{max(p * 100, 1):.1f}%'></div><div class='half'></div></div>"
            f"<div class='note'>Garis di tengah adalah 50%. Di atas itu, UdaraKita memberi peringatan.</div></div></div>")


def alasan(stasiun, tanggal, row):
    med = art["train_medians"]
    out = []
    hari_ini = row.get("max_lag1")
    if pd.notna(hari_ini):
        arah = "di atas" if hari_ini > med["max_lag1"] else "di bawah"
        out.append((f"{hari_ini:.0f}", f"ISPU hari ini, {arah} angka yang biasa terjadi (sekitar {med['max_lag1']:.0f})."))
    rata7 = row.get("max_mean7")
    if pd.notna(rata7):
        arah = "lebih kotor" if rata7 > med["max_mean7"] else "lebih bersih"
        out.append((f"{rata7:.0f}", f"Rata-rata seminggu terakhir. Udara sedang {arah} dari biasanya."))
    bulan = pd.Timestamp(tanggal).month
    d = df[(df["stasiun"] == stasiun) & (df["tanggal"].dt.month == bulan)]
    if len(d):
        persen = d["kategori"].isin(TIDAK_SEHAT).mean()
        out.append((f"{persen:.0%}", f"Bagian hari di bulan {BULAN[bulan - 1]} yang biasanya tidak sehat di wilayah ini."))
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


def kotak():
    kotak.n = getattr(kotak, "n", 0) + 1
    try:
        return st.container(border=True, key=f"ukpanel{kotak.n}")
    except TypeError:  # Streamlit versi lama
        return st.container(border=True)


def panel_grafik(judul, atas, fig, bawah=""):
    with kotak():
        st.markdown(f"<h3 style='font-size:17px;font-weight:700;color:{INK};margin:0;padding:0'>{judul}</h3>{atas}",
                    unsafe_allow_html=True)
        st.pyplot(fig)
        plt.close(fig)
        if bawah:
            st.markdown(f"<p class='uk-small' style='margin:0'>{bawah}</p>", unsafe_allow_html=True)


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
        st.markdown(html_langit(label, p, f"{tanggal_id(besok)}, stasiun {s}", kalimat, sub),
                    unsafe_allow_html=True)

        aktual = hasil["kategori_besok_aktual"]
        if aktual:
            tepat = (label == "Sehat") == (aktual in ("BAIK", "SEDANG"))
            bg = "#DDEFE2" if tepat else "#F8DEDE"
            st.markdown(f"<span class='uk-result' style='--bg:{bg}'>Kenyataannya tercatat "
                        f"{NAMA_KAT.get(aktual, aktual).lower()}. "
                        f"{'Prakiraannya tepat.' if tepat else 'Prakiraannya meleset.'}</span>",
                        unsafe_allow_html=True)

        panel("Yang bisa dilakukan sekolah",
              f"<ul class='uk-check' style='--c:{warna}'>" + "".join(f"<li>{t}</li>" for t in SARAN[label]) + "</ul>")
        panel("Kenapa prakiraannya begitu", baris(alasan(stasiun, tanggal, hasil["row"])))
        legenda = ("<div class='uk-key' style='margin-top:8px'>" + "".join(
            f"<span><i style='background:{k[3]}'></i>{k[1]}</span>" for k in KATEGORI[:4]) + "</div>")
        panel_grafik("Dua minggu terakhir", legenda, grafik_14_hari(stasiun, tanggal))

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
    st.markdown(f"<p class='uk-p' style='margin:18px 0 14px;font-size:17px'>Dari 2010 sampai 2025, sekitar "
                f"<b>{tidak_sehat.mean() * 100:.0f} dari setiap 100 hari</b> udara Jakarta tercatat tidak sehat. "
                f"Jumlahnya sangat bergantung pada bulan.</p>", unsafe_allow_html=True)

    per_bulan = tidak_sehat.groupby(df["tanggal"].dt.month).mean() * 100
    panel_grafik("Persentase hari tidak sehat per bulan", "", grafik_bulan(per_bulan),
                 "Juli sampai November (kuning) adalah masa udara paling sering kotor. "
                 "Desember sampai Februari, saat musim hujan, paling bersih.")

    per_w = (tidak_sehat.groupby(df["stasiun"]).mean() * 100).sort_values(ascending=False)
    panel("Persentase hari tidak sehat per wilayah",
          baris([(f"{v:.0f}%", nama_wilayah(k)) for k, v in per_w.items()]))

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
    st.markdown("<div style='height:18px'></div>", unsafe_allow_html=True)

    panel("Cara kerjanya",
          "<p class='uk-p'>UdaraKita belajar dari catatan ISPU harian lima stasiun pemantau di Jakarta sejak 2010. "
          "Untuk menebak besok, ia melihat angka hari ini, rata-rata beberapa hari terakhir, dan bulan apa sekarang.</p>"
          "<p class='uk-p' style='margin:0'>Modelnya Random Forest: 300 pohon keputusan yang masing-masing memberi "
          "tebakan. Tebakan yang paling banyak dipilih menjadi hasil akhirnya.</p>")

    teks_base = ""
    if base:
        teks_base = (f"<p class='uk-small' style='margin:12px 0 0'>Sebagai pembanding, menebak \"besok sama dengan "
                     f"hari ini\" hanya menangkap {base['recall_tidak_sehat'] * 100:.0f} dari 100 hari tidak sehat, "
                     f"walaupun angka benarnya lebih tinggi ({base['accuracy'] * 100:.0f}%). Itu karena sebagian besar "
                     f"hari di Jakarta memang aman, jadi tebakan \"aman\" hampir selalu benar.</p>")
    panel(f"Hasil uji pada {METRIK['n_test']:,} hari yang belum pernah dilihat model".replace(",", "."),
          baris([(f"{rf['accuracy'] * 100:.0f}", "dari 100 hari, prakiraannya benar."),
                 (f"{rf['recall_tidak_sehat'] * 100:.0f}", "dari 100 hari yang ternyata tidak sehat, sudah diperingatkan sehari sebelumnya."),
                 (f"{rf['precision_tidak_sehat'] * 100:.0f}", "dari 100 peringatan, udaranya memang tidak sehat.")])
          + teks_base)

    panel("Batasannya",
          "<ul class='uk-check' style='--c:#8C9AA3'>"
          "<li>Lonjakan mendadak, seperti malam tahun baru, sering tidak tertebak.</li>"
          "<li>Belum memakai data cuaca seperti hujan dan angin.</li>"
          "<li>Hanya lima stasiun, jadi tidak semua bagian Jakarta terwakili.</li>"
          "<li>Untuk keputusan kesehatan, tetap cek informasi resmi pemerintah.</li></ul>")

    with st.expander("Detail teknis"):
        tabel = pd.DataFrame(METRIK["hasil"]).T.sort_values("f1_macro", ascending=False)
        tabel.columns = ["Akurasi", "F1-macro", "Presisi (tidak sehat)", "Recall (tidak sehat)"]
        st.dataframe(tabel.style.format("{:.3f}"))
        g1, g2 = st.columns(2)
        g1.image(str(ROOT / "reports" / "confusion_matrix.png"), caption="Confusion matrix")
        g2.image(str(ROOT / "reports" / "feature_importance.png"), caption="Fitur paling berpengaruh")
        st.caption(f"Data latih {METRIK['n_train']:,} baris, data uji {METRIK['n_test']:,} baris. "
                   f"Data dibagi berdasarkan waktu, uji mulai {METRIK['periode_uji_mulai']}.".replace(",", "."))

st.markdown("<p class='uk-small' style='margin-top:36px'>Sumber data: ISPU DKI Jakarta, Satu Data Jakarta "
            "(melalui Kaggle). Prakiraan bisa salah.</p>", unsafe_allow_html=True)
