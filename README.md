# UdaraKita: Prediksi Kualitas Udara (ISPU) Jakarta untuk Besok

Aplikasi berbasis machine learning yang memprediksi apakah kualitas udara **besok** di stasiun pemantau
DKI Jakarta akan masuk kategori **Sehat** (Baik/Sedang) atau **Tidak Sehat**, lalu memberi rekomendasi
kegiatan untuk sekolah beserta penjelasan alasan prediksinya.

SDG 11: Sustainable Cities and Communities, masalah polusi udara di area padat penduduk.

## Struktur folder
```
ispu-project/
├── app.py                  # aplikasi Streamlit
├── requirements.txt
├── data/
│   ├── raw/                # taruh file CSV ISPU asli di sini
│   └── processed/          # hasil pembersihan (otomatis)
├── models/                 # model terlatih (otomatis)
├── reports/                # metrik dan grafik untuk laporan (otomatis)
├── src/
│   ├── prepare_data.py     # 1. membersihkan data
│   ├── features.py         #    pembuatan fitur (lag, rata-rata bergerak, musim)
│   ├── train.py            # 2. melatih dan membandingkan model
│   └── predict.py          #    logika prediksi dan penjelasan untuk aplikasi
└── tests/make_fake_data.py # data TIRUAN, hanya untuk mengetes kode
```

## Instalasi
Butuh Python 3.10 atau lebih baru.
```bash
pip install -r requirements.txt
```

## Cara menjalankan
1. **Unduh data ISPU** dari Kaggle ("Air Quality Index in Jakarta", senadu34) atau
   Satu Data Jakarta (data.jakarta.go.id, cari "ISPU"). Taruh semua file `.csv` di `data/raw/`.
   Hapus `FAKE_ispu_test.csv` kalau ada.
2. **Bersihkan data:**
   ```bash
   python src/prepare_data.py
   ```
3. **Latih model:**
   ```bash
   python src/train.py --start 2021-01-01
   ```
   `--start` membatasi data mulai tahun tertentu (PM2.5 baru tersedia sekitar 2021).
   Hapus opsi ini untuk memakai semua data. Hasil evaluasi muncul di layar dan di folder `reports/`.
4. **Jalankan aplikasi:**
   ```bash
   streamlit run app.py
   ```
   Browser akan terbuka di `http://localhost:8501`.

## Cara memakai aplikasi
- **Prediksi Besok:** pilih stasiun dan tanggal acuan ("hari ini"). Aplikasi menampilkan kategori
  besok, peluang tidak sehat, rekomendasi untuk sekolah, dan 3 faktor yang paling memengaruhi
  prediksi. Untuk tanggal yang sudah lewat, kategori sebenarnya juga ditampilkan sebagai pembanding.
- **Tren Kualitas Udara:** grafik ISPU bulanan, pola musiman, dan distribusi kategori.
- **Tentang Model:** perbandingan model, confusion matrix, fitur paling berpengaruh, serta keterbatasan.

## Metode singkat
- Target: kategori ISPU hari berikutnya (H+1), diringkas jadi 2 kelas.
- Fitur: nilai polutan hari ini dan 1, 2, 6 hari sebelumnya, rata-rata 3 dan 7 hari, perubahan
  dari kemarin, bulan, hari dalam minggu, musim kemarau, serta stasiun.
- Model yang dibandingkan: baseline "besok = hari ini", Logistic Regression, Decision Tree,
  Random Forest, dan Gradient Boosting.
- Split data **berdasarkan waktu** (data terbaru dipakai sebagai data uji) supaya tidak ada kebocoran informasi.
- Metrik: accuracy, F1-macro, serta precision dan recall kelas *Tidak Sehat*.

## Deploy (opsional)
Unggah folder ini ke GitHub (sertakan `data/processed/`, `models/`, `reports/`), lalu deploy
gratis di Streamlit Community Cloud dengan `app.py` sebagai file utama.
