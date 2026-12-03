# Dashboard Turnover Karyawan (Twitter/X)

Dashboard Streamlit untuk mengklasifikasikan **alasan karyawan resign** dari tweet berbahasa Indonesia dan menjelaskan faktor pendorongnya dengan **TF-IDF + XGBoost + SHAP**.

![Overview](docs/overview.png)

## Fitur

| Halaman | Isi |
|---|---|
| **Overview Dataset** | Ranking kategori alasan resign berdasarkan total nilai SHAP |
| **Preprocessing Pipeline** | Unggah CSV hasil crawling (kolom `full_text`) → cleaning, stemming (Sastrawi), filter tweet terkait turnover, label awal berbasis kamus |
| **Klasifikasi Keluhan** | Ketik keluhan/tweet → prediksi kategori + probabilitas + kata kunci kamus yang terdeteksi |
| **Alasan Utama Turnover** | Feature importance XGBoost per kata kunci |
| **Analisis SHAP Kamus** | Kontribusi rata-rata (mean \|SHAP\|) tiap kata kunci kamus |

Lima kategori: `gaji`, `budaya` (budaya kerja/atasan), `karir`, `wlb` (work-life balance), `peluang_baru`.

| Klasifikasi | SHAP |
|---|---|
| ![Klasifikasi](docs/klasifikasi.png) | ![SHAP](docs/shap.png) |

## Metode singkat

1. **Data**: 900 tweet berbahasa Indonesia tentang pekerjaan (crawling X, Januari–November 2025), seimbang 180 tweet per kategori.
2. **Preprocessing**: lowercase, hapus URL/mention/hashtag/simbol, stemming Sastrawi.
3. **Pelabelan**: kamus kata kunci per kategori (34 kata kunci).
4. **Model**: TF-IDF → XGBoost multi-kelas.
5. **Interpretasi**: feature importance XGBoost dan SHAP pada fitur kamus.

## Menjalankan secara lokal

Butuh Python 3.10–3.12.

```bash
git clone https://github.com/Maoulana/turnover-dashboard.git
cd turnover-dashboard
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

Buka `http://localhost:8501`.

> Model `.joblib` dilatih dengan scikit-learn 1.6.1, jadi versi itu dikunci di `requirements.txt`.

## Struktur

```
app.py                       # aplikasi Streamlit
tfidf_turnover.joblib        # vectorizer TF-IDF
xgb_turnover_tfidf.joblib    # model XGBoost
ranking_kamus_xgb.csv        # feature importance per kata kunci
shap_kamus_importance.csv    # mean |SHAP| per kata kunci
dataset_turnover_900.csv     # dataset teranonimkan (lihat di bawah)
docs/                        # screenshot
```

## Data & privasi

`dataset_turnover_900.csv` sudah **dianonimkan**: ID tweet, ID/username akun, tautan tweet, lokasi, dan gambar dihapus; semua mention diganti `@user`, tautan diganti `[link]`, dan waktu dipersingkat menjadi tanggal. Isi teks tweet tetap asli karena dibutuhkan untuk analisis. Dataset ini hanya untuk keperluan penelitian/pembelajaran dan tidak boleh dipakai untuk mengidentifikasi pengguna.

