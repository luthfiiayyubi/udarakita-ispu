"""
UdaraKita: prediksi kualitas udara (ISPU) Jakarta untuk besok, dengan bahasa yang mudah dipahami.
Jalankan:  streamlit run app.py
"""
import datetime as dt
import json
import sys
from pathlib import Path

import matplotlib
import matplotlib.ticker
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from predict import load_artifacts, load_data, all_features, predict_for, tanggal_id, BULAN

st.set_page_config(page_title="UdaraKita - Udara Jakarta Besok", page_icon="🌤️",
                   layout="centered", initial_sidebar_state="collapsed")

# ---------------------------------------------------------------- data tampilan
WILAYAH = {
    "DKI1": ("Jakarta Pusat", "Bundaran HI"),
    "DKI2": ("Jakarta Utara", "Kelapa Gading"),
    "DKI3": ("Jakarta Selatan", "Jagakarsa"),
    "DKI4": ("Jakarta Timur", "Lubang Buaya"),
    "DKI5": ("Jakarta Barat", "Kebon Jeruk"),
}

# Kategori dan warna resmi ISPU (Permen LHK No. 14 Tahun 2020)
KATEGORI = [
    ("BAIK", "Baik", "0–50", "#2E9D4F", "white", "Aman untuk semua orang."),
    ("SEDANG", "Sedang", "51–100", "#2F6FD0", "white", "Masih aman, tapi orang yang sensitif perlu waspada."),
    ("TIDAK SEHAT", "Tidak Sehat", "101–200", "#F2C200", "#3A3000",
     "Bisa mengganggu kesehatan, terutama anak-anak, lansia, dan penderita asma."),
    ("SANGAT TIDAK SEHAT", "Sangat Tidak Sehat", "201–300", "#D63B3B", "white", "Berisiko untuk semua orang."),
    ("BERBAHAYA", "Berbahaya", "301+", "#222222", "white", "Sangat berbahaya bagi kesehatan."),
]
WARNA_KAT = {k[0]: k[3] for k in KATEGORI}
NAMA_KAT = {k[0]: k[1] for k in KATEGORI}

SARAN = {
    "Sehat": [
        ("🏃", "Olahraga dan upacara di luar ruangan aman dilakukan."),
        ("🌳", "Jendela kelas boleh dibuka supaya udara segar masuk."),
        ("👀", "Tetap perhatikan siswa yang punya asma atau mudah sesak."),
    ],
    "Tidak Sehat": [
        ("🏫", "Pindahkan olahraga dan kegiatan fisik ke dalam ruangan."),
        ("⏱️", "Tunda atau persingkat upacara dan kegiatan di luar."),
        ("😷", "Ingatkan siswa memakai masker saat berangkat dan pulang sekolah."),
        ("💊", "Siswa yang punya asma sebaiknya membawa obatnya."),
        ("🪟", "Tutup jendela kelas yang menghadap jalan raya saat jam sibuk."),
    ],
}

CONTOH = [
    ("✅ Tebakan tepat", "DKI4", dt.date(2023, 6, 14), "Jakarta Timur, 14 Juni 2023"),
    ("🌤️ Udara aman", "DKI1", dt.date(2023, 8, 15), "Jakarta Pusat, 15 Agustus 2023"),
    ("❌ Tebakan meleset", "DKI2", dt.date(2023, 12, 31), "Jakarta Utara, 31 Desember 2023"),
]

# ---------------------------------------------------------------- gaya
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Fredoka:wght@500;600;700&family=Poppins:wght@400;500;600&display=swap');
html, body, [class*="css"], .stMarkdown, p, li, label, button { font-family: 'Poppins', sans-serif; }
h1, h2, h3, .uk-title { font-family: 'Fredoka', 'Poppins', sans-serif !important; }
.block-container { padding-top: 1.5rem; max-width: 900px; }
#MainMenu, footer { visibility: hidden; }

.uk-hero { background: linear-gradient(180deg, #CDE7F6 0%, #E8F4FB 100%); border-radius: 24px;
  padding: 28px 32px; margin-bottom: 8px; color: #1B4F7A; position: relative; overflow: hidden; }
.uk-hero .uk-title { font-size: 44px; font-weight: 700; color: #1B5E96; margin: 0; line-height: 1.1; }
.uk-hero p { font-size: 18px; margin: 8px 0 0; color: #2D4A66; max-width: 560px; }
.uk-hero .sun { position: absolute; right: 28px; top: 18px; font-size: 64px; }

.uk-card { background: #FFFFFF; border: 1px solid #DCE8F1; border-radius: 20px; padding: 20px 24px;
  color: #2D4A66; box-shadow: 0 4px 0 rgba(27,94,150,.08); margin-bottom: 12px; }
.uk-card h4 { font-family: 'Fredoka', sans-serif; color: #1B5E96; margin: 0 0 8px; font-size: 22px; }

.uk-result { border-radius: 24px; padding: 26px 30px; margin: 8px 0 14px; }
.uk-result .when { font-size: 16px; opacity: .9; }
.uk-result .big { font-family: 'Fredoka', sans-serif; font-size: 40px; font-weight: 700; line-height: 1.15; margin: 4px 0; }
.uk-result .mean { font-size: 17px; }

.uk-meter { background: #FFFFFF; border: 1px solid #DCE8F1; border-radius: 20px; padding: 18px 24px; color: #2D4A66; margin-bottom: 12px; }
.uk-meter .track { position: relative; height: 18px; border-radius: 9px; margin: 12px 0 6px;
  background: linear-gradient(90deg, #2E9D4F 0%, #9CCB3B 35%, #F2C200 55%, #E8862A 75%, #D63B3B 100%); }
.uk-meter .pin { position: absolute; top: -7px; width: 6px; height: 32px; background: #1E2F40; border-radius: 3px;
  box-shadow: 0 0 0 3px #FFFFFF; }
.uk-meter .scale { display: flex; justify-content: space-between; font-size: 13px; color: #5B7490; }

.uk-tip { display: flex; gap: 12px; align-items: flex-start; background: #FFFFFF; border: 1px solid #DCE8F1;
  border-radius: 16px; padding: 12px 16px; margin-bottom: 8px; color: #2D4A66; font-size: 16px; }
.uk-tip .ic { font-size: 24px; line-height: 1; }

.uk-stat { background: #FFFFFF; border: 1px solid #DCE8F1; border-radius: 20px; padding: 18px; text-align: center;
  color: #2D4A66; height: 100%; }
.uk-stat .num { font-family: 'Fredoka', sans-serif; font-size: 44px; font-weight: 700; color: #1B5E96; line-height: 1.1; }
.uk-stat .txt { font-size: 15px; margin-top: 6px; }

.uk-legend { display: flex; flex-wrap: wrap; gap: 8px; margin: 4px 0 12px; }
.uk-chip { border-radius: 999px; padding: 4px 12px; font-size: 13px; font-weight: 600; }
.uk-note { font-size: 14px; color: #5B7490; }
</style>
""", unsafe_allow_html=True)


# ---------------------------------------------------------------- data & model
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
    return f"{w} ({s})" if s else w


def tingkat(p):
    if p < 0.3:
        return "rendah"
    if p < 0.5:
        return "sedang"
    if p < 0.7:
        return "cukup tinggi"
    return "tinggi"


def html_kartu_hasil(label, p, besok):
    if label == "Tidak Sehat":
        bg, fg, ikon = "#F2C200", "#3A3000", "😷"
        judul = "Udara diperkirakan TIDAK SEHAT"
        arti = "Sebaiknya kurangi kegiatan di luar ruangan, terutama untuk anak-anak."
    else:
        bg, fg, ikon = "#2E9D4F", "#FFFFFF", "😊"
        judul = "Udara diperkirakan SEHAT"
        arti = "Kegiatan di luar ruangan aman dilakukan."
    return (f"<div class='uk-result' style='background:{bg};color:{fg}'>"
            f"<div class='when'>Prakiraan untuk {besok}</div>"
            f"<div class='big'>{ikon} {judul}</div>"
            f"<div class='mean'>{arti}</div></div>")


def html_meter(p):
    posisi = min(max(p * 100, 1), 99)
    return (f"<div class='uk-meter'><b>Peluang udara tidak sehat: {p:.0%}</b> ({tingkat(p)})"
            f"<div class='track'><div class='pin' style='left:calc({posisi}% - 3px)'></div></div>"
            f"<div class='scale'><span>0% · pasti aman</span><span>50%</span><span>100% · pasti tidak sehat</span></div>"
            f"<div class='uk-note' style='margin-top:6px'>Kalau peluangnya di atas 50%, UdaraKita memberi peringatan.</div></div>")


def alasan_sederhana(stasiun, tanggal, row):
    """Alasan prediksi dalam bahasa sehari-hari."""
    med = art["train_medians"]
    out = []
    hari_ini = row.get("max_lag1")
    data_hari_ini = df[(df["stasiun"] == stasiun) & (df["tanggal"] == pd.Timestamp(tanggal))]
    if pd.notna(hari_ini):
        kat = NAMA_KAT.get(data_hari_ini["kategori"].iloc[0], "") if len(data_hari_ini) else ""
        kat = f", kategori {kat}" if kat else ""
        banding = "lebih tinggi" if hari_ini > med["max_lag1"] else "lebih rendah"
        out.append(("📍", f"Hari ini nilai ISPU-nya <b>{hari_ini:.0f}</b>{kat}. "
                          f"Ini {banding} dari biasanya (sekitar {med['max_lag1']:.0f})."))
    rata7 = row.get("max_mean7")
    if pd.notna(rata7):
        banding = "lebih kotor" if rata7 > med["max_mean7"] else "lebih bersih"
        out.append(("📅", f"Rata-rata seminggu terakhir <b>{rata7:.0f}</b>, jadi udaranya sedang "
                          f"{banding} dari biasanya."))
    bulan = pd.Timestamp(tanggal).month
    d = df[df["stasiun"] == stasiun]
    d = d[d["tanggal"].dt.month == bulan]
    if len(d):
        persen = d["kategori"].isin(["TIDAK SEHAT", "SANGAT TIDAK SEHAT", "BERBAHAYA"]).mean()
        if bulan in (7, 8, 9, 10, 11):
            musim = "Juli sampai November adalah masa udara Jakarta paling sering kotor."
        elif bulan in (12, 1, 2):
            musim = "Saat musim hujan seperti ini, udara Jakarta biasanya lebih bersih."
        else:
            musim = "Bulan ini berada di masa peralihan antara musim hujan dan kemarau."
        out.append(("🗓️", f"Di bulan {BULAN[bulan - 1]}, sekitar <b>{persen:.0%}</b> hari di wilayah ini "
                           f"udaranya tidak sehat. {musim}"))
    return out


def grafik_14_hari(stasiun, tanggal, label):
    akhir = pd.Timestamp(tanggal)
    hari = pd.date_range(akhir - pd.Timedelta(days=13), akhir)
    d = (df[df["stasiun"] == stasiun].drop_duplicates("tanggal")
         .set_index("tanggal").reindex(hari))
    fig, ax = plt.subplots(figsize=(9, 3.4), dpi=150)
    fig.patch.set_alpha(0)
    ax.set_facecolor("none")
    for i, (t, r) in enumerate(d.iterrows()):
        if pd.isna(r["max"]):
            ax.text(i, 4, "tidak\nada data", ha="center", va="bottom", fontsize=7, color="#8AA0B5")
            continue
        warna = WARNA_KAT.get(r["kategori"], "#9AA9B8")
        ax.bar(i, r["max"], width=0.72, color=warna, edgecolor="white", linewidth=1.5)
        ax.text(i, r["max"] + 3, f"{r['max']:.0f}", ha="center", va="bottom", fontsize=8, color="#2D4A66")
    # batang "besok"
    i = len(hari)
    warna_b = "#F2C200" if label == "Tidak Sehat" else "#2E9D4F"
    ax.bar(i, 100, width=0.72, color="none", edgecolor=warna_b, linewidth=2, linestyle="--")
    ax.text(i, 50, "?", ha="center", va="center", fontsize=20, fontweight="bold", color=warna_b)
    ax.axhline(100, color="#D63B3B", linewidth=1.2, linestyle=(0, (4, 3)))
    ax.text(1.0, 1.02, "- - -  garis merah = batas udara tidak sehat (ISPU 100)", transform=ax.transAxes,
            ha="right", va="bottom", fontsize=8, color="#D63B3B")
    ax.set_xticks(range(len(hari) + 1))
    ax.set_xticklabels([f"{t.day}/{t.month}" for t in hari] + ["Besok"], fontsize=8, color="#2D4A66")
    ax.set_xlim(-0.6, len(hari) + 0.6)
    top = max(130, (d["max"].max() if d["max"].notna().any() else 0) + 25)
    ax.set_ylim(0, top)
    ax.set_ylabel("Nilai ISPU", fontsize=9, color="#2D4A66")
    ax.tick_params(axis="y", labelsize=8, colors="#5B7490")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#C9D6E2")
    fig.tight_layout()
    return fig


def legenda_html():
    chips = "".join(f"<span class='uk-chip' style='background:{k[3]};color:{k[4]}'>{k[1]} {k[2]}</span>"
                    for k in KATEGORI)
    return f"<div class='uk-legend'>{chips}</div>"


def grafik_batang(nilai, label_x, judul_y, sorot=None, horizontal=False):
    fig, ax = plt.subplots(figsize=(9, 3.6 if not horizontal else 2.8), dpi=150)
    fig.patch.set_alpha(0)
    ax.set_facecolor("none")
    warna = ["#1B5E96" if (sorot and sorot(v)) else "#A9CBE6" for v in nilai]
    pos = range(len(nilai))
    if horizontal:
        ax.barh(pos, nilai, color=warna, height=0.62, edgecolor="white", linewidth=1.5)
        ax.set_yticks(list(pos))
        ax.set_yticklabels(label_x, fontsize=9, color="#2D4A66")
        ax.invert_yaxis()
        for p, v in zip(pos, nilai):
            ax.text(v + max(nilai) * 0.01, p, f"{v:.0f}%", va="center", fontsize=9, color="#2D4A66")
        ax.set_xlim(0, max(nilai) * 1.15)
        ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
        ax.set_xlabel(judul_y, fontsize=9, color="#2D4A66")
        ax.tick_params(axis="x", labelsize=8, colors="#5B7490")
    else:
        ax.bar(pos, nilai, color=warna, width=0.68, edgecolor="white", linewidth=1.5)
        ax.set_xticks(list(pos))
        ax.set_xticklabels(label_x, fontsize=9, color="#2D4A66")
        for p, v in zip(pos, nilai):
            ax.text(p, v + max(nilai) * 0.02, f"{v:.0f}%", ha="center", va="bottom", fontsize=8.5, color="#2D4A66")
        ax.set_ylim(0, max(nilai) * 1.18)
        ax.set_ylabel(judul_y, fontsize=9, color="#2D4A66")
        ax.tick_params(axis="y", labelsize=8, colors="#5B7490")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#C9D6E2")
    fig.tight_layout()
    return fig


def tampilkan(fig):
    st.pyplot(fig)
    plt.close(fig)


# ---------------------------------------------------------------- header
st.markdown("""
<div class='uk-hero'>
  <div class='sun'>🌤️</div>
  <div class='uk-title'>UdaraKita</div>
  <p>Cek perkiraan kualitas udara Jakarta <b>untuk besok</b>, supaya sekolah bisa menyiapkan kegiatan
  di luar ruangan lebih awal.</p>
</div>
""", unsafe_allow_html=True)

tab1, tab2, tab3 = st.tabs(["🔮 Prakiraan Besok", "📈 Pola Udara Jakarta", "🧠 Cara Kerja & Akurasi"])

# ================================================================ TAB 1
with tab1:
    stasiun_list = sorted(df["stasiun"].unique())
    if "wilayah" not in st.session_state:
        st.session_state["wilayah"] = "DKI4"
    if "tgl" not in st.session_state:
        st.session_state["tgl"] = dt.date(2023, 6, 14)

    def pakai_contoh(kode, tanggal):
        st.session_state["wilayah"] = kode
        st.session_state["tgl"] = tanggal

    st.markdown("##### Langkah 1 · Pilih wilayah dan tanggal")
    c1, c2 = st.columns(2)
    stasiun = c1.selectbox("Wilayah", stasiun_list, key="wilayah", format_func=nama_wilayah,
                           help="Setiap wilayah punya satu stasiun pemantau udara.")
    tgl_ada = df[df["stasiun"] == stasiun]["tanggal"]
    tmin, tmax = tgl_ada.min().date(), tgl_ada.max().date()
    if not (tmin <= st.session_state["tgl"] <= tmax):
        st.session_state["tgl"] = tmax
    tanggal = c2.date_input("Anggap hari ini tanggal", key="tgl", min_value=tmin, max_value=tmax,
                            format="DD/MM/YYYY",
                            help="Data yang tersedia sampai 28 Februari 2025. Pilih tanggal mana saja "
                                 "untuk melihat apa yang akan diprediksi UdaraKita keesokan harinya.")

    st.caption("Atau coba contoh:")
    cc = st.columns(len(CONTOH))
    for col, (judul, kode, tg, ket) in zip(cc, CONTOH):
        try:
            col.button(judul, help=ket, width="stretch", on_click=pakai_contoh, args=(kode, tg))
        except TypeError:  # Streamlit versi lama
            col.button(judul, help=ket, on_click=pakai_contoh, args=(kode, tg))

    st.markdown("##### Langkah 2 · Lihat hasilnya")
    hasil = predict_for(feats, art, stasiun, tanggal)
    if hasil is None:
        st.warning("Data untuk wilayah dan tanggal ini tidak ada. Coba pilih tanggal lain.")
    else:
        label, p = hasil["label"], hasil["prob_tidak_sehat"]
        besok = pd.Timestamp(tanggal) + pd.Timedelta(days=1)
        w, s = WILAYAH.get(stasiun, (stasiun, ""))
        st.markdown(html_kartu_hasil(label, p, f"{w}, {tanggal_id(besok)}"), unsafe_allow_html=True)
        st.markdown(html_meter(p), unsafe_allow_html=True)

        aktual = hasil["kategori_besok_aktual"]
        if aktual:
            sehat_asli = aktual in ("BAIK", "SEDANG")
            cocok = (label == "Sehat") == sehat_asli
            tanda = "✅ Tebakannya tepat." if cocok else "❌ Kali ini tebakannya meleset."
            st.markdown(f"<div class='uk-card'><h4>Bagaimana kenyataannya?</h4>"
                        f"Pada {tanggal_id(besok)}, udara di {w} ternyata masuk kategori "
                        f"<b>{NAMA_KAT.get(aktual, aktual)}</b>. {tanda}</div>", unsafe_allow_html=True)

        st.markdown("##### 🏫 Saran untuk sekolah")
        st.markdown("".join(f"<div class='uk-tip'><span class='ic'>{ic}</span><span>{t}</span></div>"
                            for ic, t in SARAN[label]), unsafe_allow_html=True)

        st.markdown("##### 🔍 Kenapa UdaraKita menebak begitu?")
        st.markdown("".join(f"<div class='uk-tip'><span class='ic'>{ic}</span><span>{t}</span></div>"
                            for ic, t in alasan_sederhana(stasiun, tanggal, hasil["row"])),
                    unsafe_allow_html=True)

        st.markdown("##### 📊 Kualitas udara 2 minggu terakhir")
        st.markdown(legenda_html(), unsafe_allow_html=True)
        tampilkan(grafik_14_hari(stasiun, tanggal, label))
        st.caption(f"Stasiun pemantau {s}. Angka di atas batang adalah nilai ISPU harian.")

    with st.expander("❓ Apa itu ISPU?"):
        st.markdown("**ISPU (Indeks Standar Pencemar Udara)** adalah angka resmi dari pemerintah "
                    "untuk menunjukkan seberapa bersih udara. Makin kecil angkanya, makin bersih udaranya.")
        st.markdown("".join(
            f"<div class='uk-tip'><span class='uk-chip' style='background:{k[3]};color:{k[4]};white-space:nowrap'>"
            f"{k[1]} · {k[2]}</span><span>{k[5]}</span></div>" for k in KATEGORI), unsafe_allow_html=True)
        st.caption("UdaraKita menggabungkan Baik dan Sedang menjadi **Sehat**, lalu Tidak Sehat ke atas "
                   "menjadi **Tidak Sehat**.")

# ================================================================ TAB 2
with tab2:
    tidak_sehat = df["kategori"].isin(["TIDAK SEHAT", "SANGAT TIDAK SEHAT", "BERBAHAYA"])
    total = tidak_sehat.mean()
    st.markdown(f"<div class='uk-card'><h4>Seberapa sering udara Jakarta tidak sehat?</h4>"
                f"Dari data 2010 sampai 2025, sekitar <b>{total * 100:.0f} dari 100 hari</b> "
                f"udaranya masuk kategori tidak sehat.</div>", unsafe_allow_html=True)

    st.markdown("##### Bulan apa udara paling sering kotor?")
    per_bulan = tidak_sehat.groupby(df["tanggal"].dt.month).mean() * 100
    batas = per_bulan.sort_values(ascending=False).iloc[4]
    tampilkan(grafik_batang(per_bulan.values, [b[:3] for b in BULAN], "% hari tidak sehat",
                            sorot=lambda v: v >= batas))
    st.caption("Batang biru tua = 5 bulan terburuk. Udara paling sering kotor saat musim kemarau "
               "(sekitar Juli–November) dan paling bersih saat musim hujan (Desember–Februari).")

    st.markdown("##### Wilayah mana yang paling sering kotor?")
    per_w = (tidak_sehat.groupby(df["stasiun"]).mean() * 100).sort_values(ascending=False)
    tampilkan(grafik_batang(per_w.values, [nama_wilayah(k) for k in per_w.index], "% hari tidak sehat",
                            sorot=lambda v: v == per_w.max(), horizontal=True))
    st.caption("Jakarta Pusat (Bundaran HI) paling jarang tidak sehat. Wilayah lain lebih sering.")

    with st.expander("📈 Lihat grafik lengkap per bulan (2010–2025)"):
        pilih = st.multiselect("Wilayah", stasiun_list, default=stasiun_list, format_func=nama_wilayah)
        d = df[df["stasiun"].isin(pilih)]
        if len(d):
            bulanan = d.set_index("tanggal").groupby("stasiun")["max"].resample("MS").mean().unstack(0)
            bulanan.columns = [WILAYAH.get(c, (c,))[0] for c in bulanan.columns]
            st.line_chart(bulanan, y_label="Rata-rata ISPU")
            st.caption("Data tahun 2022 tidak tersedia di dataset, jadi grafiknya terputus di tahun itu.")

# ================================================================ TAB 3
with tab3:
    rf = METRIK["hasil"][METRIK["model_terbaik"]]
    base = METRIK["hasil"].get("Baseline (besok = hari ini)", {})

    st.markdown("##### Cara kerjanya, singkatnya")
    langkah = [
        ("📥", "Mengumpulkan data", "Data ISPU harian dari 5 stasiun pemantau di Jakarta (2010–2025)."),
        ("🔎", "Mencari pola", "Melihat polusi hari ini, beberapa hari terakhir, dan bulan apa sekarang."),
        ("🌲", "Bertanya ke 300 'pohon'", "Model Random Forest berisi 300 pohon keputusan. Tiap pohon memberi "
                                         "tebakan, lalu suara terbanyak menang."),
        ("📣", "Memberi peringatan", "Hasilnya ditampilkan bersama saran untuk sekolah."),
    ]
    cols = st.columns(2)
    for i, (ic, j, t) in enumerate(langkah):
        cols[i % 2].markdown(f"<div class='uk-card'><h4>{ic} {j}</h4>{t}</div>", unsafe_allow_html=True)

    st.markdown("##### Seberapa bisa dipercaya?")
    st.caption(f"Diuji pada {METRIK['n_test']:,} hari yang belum pernah dilihat model "
               f"(Juli 2021–Februari 2025).".replace(",", "."))
    s1, s2, s3 = st.columns(3)
    s1.markdown(f"<div class='uk-stat'><div class='num'>{rf['accuracy'] * 100:.0f}</div>"
                f"<div class='txt'>dari 100 hari, tebakannya <b>benar</b></div></div>", unsafe_allow_html=True)
    s2.markdown(f"<div class='uk-stat'><div class='num'>{rf['recall_tidak_sehat'] * 100:.0f}</div>"
                f"<div class='txt'>dari 100 hari tidak sehat, berhasil <b>diperingatkan</b></div></div>",
                unsafe_allow_html=True)
    s3.markdown(f"<div class='uk-stat'><div class='num'>{rf['precision_tidak_sehat'] * 100:.0f}</div>"
                f"<div class='txt'>dari 100 peringatan, udaranya <b>benar-benar</b> tidak sehat</div></div>",
                unsafe_allow_html=True)

    if base:
        st.markdown(
            f"<div class='uk-card' style='margin-top:12px'><h4>Lebih baik dari tebakan biasa?</h4>"
            f"Kalau kita cuma menebak <i>“besok pasti sama dengan hari ini”</i>, hanya "
            f"<b>{base['recall_tidak_sehat'] * 100:.0f} dari 100</b> hari tidak sehat yang tertangkap. "
            f"UdaraKita menangkap <b>{rf['recall_tidak_sehat'] * 100:.0f} dari 100</b>. "
            f"Tebakan biasa memang terlihat sering benar ({base['accuracy'] * 100:.0f}%), tapi itu karena "
            f"sebagian besar hari di Jakarta memang sehat.</div>", unsafe_allow_html=True)

    st.markdown("##### Batasan yang perlu diketahui")
    st.markdown("".join(f"<div class='uk-tip'><span class='ic'>{ic}</span><span>{t}</span></div>" for ic, t in [
        ("🎆", "Lonjakan polusi mendadak (misalnya malam tahun baru) sering tidak tertebak."),
        ("🌧️", "Model belum memakai data cuaca seperti hujan dan angin."),
        ("📍", "Hanya ada 5 stasiun, jadi tidak semua sudut Jakarta terwakili."),
        ("🏥", "Untuk keputusan kesehatan, tetap cek informasi resmi dari pemerintah."),
    ]), unsafe_allow_html=True)

    with st.expander("🔧 Detail teknis (untuk yang penasaran)"):
        tabel = pd.DataFrame(METRIK["hasil"]).T.sort_values("f1_macro", ascending=False)
        tabel.columns = ["Akurasi", "F1-macro", "Presisi (tidak sehat)", "Recall (tidak sehat)"]
        st.dataframe(tabel.style.format("{:.3f}"))
        g1, g2 = st.columns(2)
        g1.image(str(ROOT / "reports" / "confusion_matrix.png"), caption="Confusion matrix")
        g2.image(str(ROOT / "reports" / "feature_importance.png"), caption="Fitur paling berpengaruh")
        st.caption(f"Data latih {METRIK['n_train']:,} baris, data uji {METRIK['n_test']:,} baris, "
                   f"dibagi berdasarkan waktu (uji mulai {METRIK['periode_uji_mulai']}).".replace(",", "."))

st.markdown("<p class='uk-note' style='text-align:center;margin-top:28px'>Data: ISPU DKI Jakarta (Satu Data "
            "Jakarta, via Kaggle). Prakiraan bisa salah, jadi gunakan sebagai bahan pertimbangan.</p>",
            unsafe_allow_html=True)
