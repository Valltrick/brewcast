# BrewCast — Prediksi Permintaan Penjualan & Rekomendasi Persediaan Produk Coffee Shop Berdasarkan Pola Waktu dan Lokasi

Dokumentasi komprehensif Proyek Akhir Data Science (**CRISP-DM**) yang menggabungkan eksplorasi pola permintaan, **benchmark terpadu 21 model dari 3 anggota kelompok**, simulasi *backtest* kebijakan persediaan, hingga spesifikasi & arsitektur **Deployment (Decision Support System)**.

---

## 1. Ringkasan Proyek & Kontribusi Kelompok

Proyek ini menyelesaikan permasalahan operasional pada jaringan **Coffee Shop** di 3 cabang (**Astoria**, **Hell's Kitchen**, **Lower Manhattan**) selama periode **1 Januari – 30 Juni 2023** (149.116 transaksi, 181 hari, 9 kategori produk, 80 detail produk):
- **Risiko Kekurangan Stok (*Stockout*):** Permintaan tumbuh hampir 2× lipat dari Januari ke Juni dengan jam sibuk (*rush hour*) tajam pada pukul 07:00–10:00 pagi.
- **Risiko Kelebihan Stok & Produk Basi (*Overstock / Waste*):** Produk *fresh* seperti **Bakery** memiliki umur simpan pendek ($S = 2$ hari), sedangkan 5 kategori kecil bersifat *intermittent* (26%–70% hari tanpa transaksi).

### Sinergi 3 Notebook Anggota Kelompok
| Notebook Anggota | Granularitas Eksplorasi | Skema Validasi Asli | Jml Model | Model Terbaik Asli | Kontribusi ke Sistem Deployment |
|---|---|---|---:|---|---|
| [`UAS DS_682024080.ipynb`](UAS%20DS_682024080.ipynb) | Harian × Lokasi × `product_id` (SKU) | Time-split (Val: Mei, Test: Juni) | 9 | **Random Forest** (Test WAPE 35,82%, MAE 2,54) | Kalkulasi kebutuhan *restock* bersih ($\text{Target Stok} - \text{Stok Saat Ini}$) & rincian level produk |
| [`UAS_682024010_CoffeeShop_Regression.ipynb`](UAS_682024010_CoffeeShop_Regression.ipynb) | Per Jam × Lokasi Cabang | Random Split 80/20 | 10 | **Hist Gradient Boosting** ($R^2 = 0,6578$, MAE 8,91) | Estimasi *rush hour* per jam & kuota persiapan harian barista |
| [`coffee_demand_forecast_v2_enhanced.ipynb`](coffee_demand_forecast_v2_enhanced.ipynb) | Harian × Lokasi × `product_category` (27 seri) | 13-Fold Rolling-Origin CV ($H=7$) | 12 | **Segmented_Regime_Hybrid** (WAPE 18,35%, MAE 9,72) | Fitur bebas *leakage* (`shift >= 7`), *Target Detrending*, formula stok pengaman & *shelf-life cap* |

---

## 2. Benchmark Terpadu (*Apples-to-Apples*) — 21 Model Kelompok

Karena ketiga notebook memiliki skala target yang berbeda (per SKU vs per jam vs per kategori), skrip [`compare_all_models.py`](compare_all_models.py) menyatukan **seluruh 21 arsitektur model unik** dari ketiga anggota ke dalam satu evaluasi yang adil:
- **Granularitas:** Grid harian lengkap `181 hari × 3 lokasi × 9 kategori = 4.887 baris` (hari tanpa transaksi diisi `0`).
- **Fitur Bebas Kebocoran (*Direct Strategy*):** 27 fitur numerik (`shift >= 7` untuk seluruh lag, rolling, EWMA `ewm_7_s7`, dan indikator nol `zero_rate_14_s7`) + *one-hot* lokasi & kategori.
- **Skema Validasi:** **13-Fold Rolling-Origin Expanding-Window CV** (`min_train_days=84`, `horizon=7`, `step=7` → 2.457 prediksi uji per model).

### Leaderboard Hasil Evaluasi 21 Model ([`reports/comparison_all_group_models.csv`](reports/comparison_all_group_models.csv))

| Rank | Model | Sumber Notebook | WAPE (%) | MAE (Unit) | RMSE (Unit) | $R^2$ | Bias | Runtime 13-Fold |
|---:|---|---|---:|---:|---:|---:|---:|---:|
| **1** | **`Ensemble_Detrend_Poisson`** | v2 (Ensemble) | **18,73 ± 1,36%** | **9,92** | **17,33** | **0,9438** | -0,48 | 19,70s |
| **2** | `Segmented_Regime_Hybrid` | v2 (Hybrid) | 18,76 ± 2,10% | 9,94 | 17,72 | 0,9413 | -1,51 | 23,76s |
| **3** | **`Detrended_XGBoost`** | v2 (Detrended) | **19,17 ± 1,13%** | 10,19 | 17,84 | 0,9405 | +0,51 | **3,45s** |
| **4** | `HistGB_Poisson` | v2 (Distribusi) | 19,42 ± 2,83% | 10,27 | 18,99 | 0,9325 | -2,37 | 8,01s |
| **5** | `HistGradientBoosting` | 010 | 19,42 ± 1,31% | 10,31 | 18,05 | 0,9390 | -0,18 | 3,57s |
| **6** | `CatBoost` | v2 | 19,50 ± 1,64% | 10,30 | 17,54 | 0,9424 | -0,53 | 8,03s |
| **7** | `Detrended_RF` | v2 (Detrended) | 19,65 ± 1,66% | 10,39 | 17,66 | 0,9416 | +0,43 | 8,24s |
| **8** | `GradientBoosting` | 080 / 010 | 19,99 ± 1,52% | 10,60 | 18,66 | 0,9348 | -0,65 | 54,39s |
| **9** | `XGBoost_Tweedie` | v2 (Distribusi) | 20,11 ± 2,85% | 10,70 | 19,47 | 0,9291 | -3,41 | 4,06s |
| **10** | `RandomForest` | 080 / 010 / v2 | 20,14 ± 1,56% | 10,66 | 18,86 | 0,9334 | -0,52 | 17,08s |
| **11** | `XGBoost` | 080 / v2 | 20,23 ± 2,22% | 10,72 | 19,11 | 0,9316 | -1,03 | 3,25s |
| **12** | `LinearRegression` | 080 / 010 / v2 | 20,40 ± 3,40% | 10,73 | 17,84 | 0,9404 | +3,15 | 0,84s |
| **13** | `ExtraTrees` | 080 / 010 | 20,48 ± 2,01% | 10,83 | 19,15 | 0,9314 | -0,62 | 7,40s |
| **14** | `Ridge` | 080 / 010 | 21,11 ± 3,52% | 11,13 | 18,40 | 0,9366 | +3,70 | 0,70s |
| **15** | `BayesianRidge` | 010 | 21,30 ± 3,65% | 11,22 | 18,39 | 0,9367 | +3,60 | 0,76s |
| **16** | `Lasso` | 080 | 21,84 ± 3,25% | 11,50 | 18,37 | 0,9369 | +3,12 | 3,41s |
| **17** | `KNN (k=7)` | 010 | 22,58 ± 2,90% | 11,91 | 20,58 | 0,9207 | -5,60 | 0,75s |
| **18** | `MovingAverage_7` | v2 (Baseline) | 22,72 ± 1,60% | 12,09 | 20,74 | 0,9195 | -2,14 | 1,53s |
| **19** | `DecisionTree` | 080 / 010 | 24,76 ± 1,80% | 13,13 | 24,21 | 0,8903 | -0,06 | 1,07s |
| **20** | `SeasonalNaive` | v2 (Baseline) | 26,74 ± 2,03% | 14,19 | 24,54 | 0,8873 | -2,14 | 2,19s |
| **21** | `AdaBoost` | 010 | 31,42 ± 4,87% | 16,64 | 21,93 | 0,9100 | +6,18 | 20,06s |

### Keputusan Model untuk Deployment
1. **Model Produksi Utama (*Primary Engine*): `Ensemble_Detrend_Poisson`**
   - Rata-rata prediksi dari `Detrended_XGBoost`, `Detrended_RF`, dan `HistGB_Poisson`.
   - Mencapai **WAPE 18,73% ± 1,36%** (di bawah target $< 20\%$), **$R^2 = 0,9438$**, dan **Bias -0,48 unit**.
2. **Model Alternatif Cepat (*Fast Single-Model Engine*): `Detrended_XGBoost`**
   - Memprediksi *residual* di atas tren $\text{EWMA}_7$ (`ewm_7_s7`) dengan **WAPE 19,17% ± 1,13%** (paling stabil antar-fold) dan waktu eksekusi hanya **3,45 detik**.

---

## 3. Metodologi Persediaan & Jadwal Persiapan (*Inventory Planning*)

Parameter operasional dikonfigurasi di [`config.yaml`](config.yaml) dan diimplementasikan di [`src/inventory.py`](src/inventory.py):
- **Tingkat Layanan (*Service Level*):** $95\% \implies z = 1,645$ (dapat disimulasikan $85\%\text{–}99\%$ di dashboard).
- **Periode Tinjau (*Review Period*, $R$):** $1\text{ hari}$.
- **Waktu Tunggu (*Lead Time*, $L$):**
  - `Bakery`: $1\text{ hari}$ (dibatasi umur simpan $S = 2\text{ hari}$)
  - `Coffee`, `Tea`, `Drinking Chocolate`, `Flavours`: $2\text{ hari}$
  - `Coffee beans`, `Loose Tea`, `Packaged Chocolate`, `Branded`: $7\text{ hari}$

### Rumus Transformasi Prediksi ($\hat{d}$) ke Rekomendasi Stok
Dengan simpangan baku galat $\sigma$ per seri dari residual CV:
$$\text{Safety Stock (SS)} = z \cdot \sigma \cdot \sqrt{L}$$
$$\text{Reorder Point (ROP)} = \hat{d} \cdot L + \text{SS}$$
$$\text{Target Stock} = \min\left(\hat{d} \cdot (L + R) + z \cdot \sigma \cdot \sqrt{L + R},\; \hat{d} \cdot S + z \cdot \sigma \cdot \sqrt{S}\right)$$
$$\text{Rekomendasi Tambahan Order (PO)} = \max\left(0,\; \lceil\text{Target Stock}\rceil - \text{Stok Saat Ini}\right)$$

---

## 4. Arsitektur & Alur Deployment (*BrewCast Streamlit DSS*)

Aplikasi deployment [`app.py`](app.py) dirancang murni untuk kebutuhan operasional harian Coffee Shop dan **hanya menggunakan model terbaik hasil evaluasi (`Ensemble_Detrend_Poisson`)** dari [`models/best_deployment_model.joblib`](models/best_deployment_model.joblib).

```mermaid
flowchart TD
    A["Data Transaksi Historis<br/>(Coffee Shop Sales.xlsx)"] --> B["Feature Engineering (shift >= 7)<br/>27 Fitur Kalender, Lag, Rolling, EWMA"]
    C["Artefak Model Terbaik<br/>(models/best_deployment_model.joblib)"] --> D["Production Inference Engine<br/>Ensemble_Detrend_Poisson"]
    B --> D
    D --> E["Kalkulator Persediaan & Shelf-Life Cap<br/>(src/inventory.py & config.yaml)"]
    E --> F["Tab 1: Perencanaan Stok 7 Hari & Purchase Order"]
    E --> G["Tab 2: Jadwal Persiapan Barista & Jam Sibuk"]
    E --> H["Tab 3: Tren Penjualan & Menu Terlaris Cabang"]
```

### Rincian 3 Tab Operasional Aplikasi Deployment
1. **Tab 1 — Perencanaan Stok 7 Hari & Purchase Order (`01–07 Juli 2023`):**
   - Pengaturan gudang di sidebar (Cabang, Kategori, *Service Level*, Stok Gudang Saat Ini, Waktu Kirim Pemasok).
   - KPI Operasional, grafik Prediksi vs ROP vs Target Stock, proteksi kesegaran *Bakery* (maksimum stok 2 hari), matriks jadwal stok harian, dan tombol **Unduh CSV Purchase Order (PO)** untuk dikirim ke pemasok.
2. **Tab 2 — Jadwal Persiapan Barista & Jam Sibuk (*Rush Hour*):**
   - Papan jadwal waktu mulai *prep* dapur (`recommended_prep_start` = 1 jam sebelum 3 jam puncak), grafik profil jam sibuk per cabang, serta kalkulator kuota sajian & persiapan barista per jam.
3. **Tab 3 — Tren Penjualan & Menu Terlaris Cabang:**
   - Grafik kesinambungan penjualan aktual 60 hari terakhir yang disambung langsung dengan proyeksi permintaan dan target stok 7 hari ke depan, ditambah daftar 12 varian menu terlaris untuk prioritas alokasi bahan baku di cabang terpilih.

---

## 5. Struktur Direktori Proyek

```text
TA/
├── README.md                                       # Dokumentasi utama proyek & deployment
├── config.yaml                                     # Konfigurasi parameter data, CV, fitur, dan inventori
├── requirements.txt                                # Daftar pustaka Python yang digunakan
├── Coffee Shop Sales.xlsx                          # Dataset mentah transaksi (149.116 baris)
├── compare_all_models.py                           # Skrip benchmark 21 model kelompok & pelatihan model deployment
├── coffee_demand_forecast_v2_enhanced.ipynb        # Notebook utama CRISP-DM (682024012 - 27 seri harian)
├── UAS DS_682024080.ipynb                          # Notebook kelompok (682024080 - harian per product_id)
├── UAS_682024010_CoffeeShop_Regression.ipynb       # Notebook kelompok (682024010 - regresi per jam)
├── src/
│   ├── data.py                                     # Pemuatan data & pembuatan grid harian lengkap (4.887 baris)
│   ├── features.py                                 # Rekayasa fitur kalender, lag, rolling (shift >= 7)
│   ├── models.py                                   # Antarmuka model peramalan baseline, statistik, dan ML
│   ├── cv.py                                       # Rolling-origin expanding-window CV & tuning bebas leakage
│   ├── metrics.py                                  # Metrik evaluasi MAE, RMSE, WAPE, dan Bias
│   └── inventory.py                                # Safety stock, ROP, target stock, backtest, & jam persiapan
├── models/
│   └── best_deployment_model.joblib                # Artefak model deployment terlatih (100% data historis)
├── data/processed/
│   ├── daily_grid.csv                              # Grid harian lengkap (181 hari × 3 cabang × 9 kategori)
│   ├── backtest_simulasi.csv                       # Hasil simulasi backtest harian Kebijakan A vs B
│   └── rekomendasi_stok_7hari_v2.csv               # Rekomendasi stok 7 hari ke depan (27 seri)
└── reports/
    ├── comparison_all_group_models.csv             # Tabel hasil benchmark 21 model kelompok
    ├── deployment_forecast_7d.csv                  # Hasil prediksi & rekomendasi stok dari artefak deployment
    ├── hasil_evaluasi_v2.csv                       # Hasil evaluasi detail per lokasi & kategori
    └── figures/                                    # Kumpulan visualisasi EDA, CV, backtest, dan perbandingan model
```

---

## 6. Cara Menjalankan Proyek

### A. Persiapan Lingkungan Virtual
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### B. Menjalankan Benchmark 21 Model Kelompok & Melatih Artefak Deployment
```powershell
.\.venv\Scripts\python.exe compare_all_models.py
```
Perintah di atas akan:
1. Mengevaluasi 21 model dari ketiga notebook kelompok dengan 13-Fold Rolling-Origin CV.
2. Menyimpan tabel peringkat di `reports/comparison_all_group_models.csv` dan grafik di `reports/figures/`.
3. Melatih ulang model juara pada 100% data historis dan menyimpan bundel model ke `models/best_deployment_model.joblib`.
4. Menghasilkan prediksi & rekomendasi stok 7 hari (`2023-07-01` s.d. `2023-07-07`) di `reports/deployment_forecast_7d.csv`.

### C. Menjalankan Pengujian Otomatis (*Unit Tests* & Validasi Anti-Leakage)
```powershell
.\.venv\Scripts\pytest.exe -q
```

### D. Menjalankan Aplikasi Deployment Streamlit (Setelah `app.py` Dibuat)
```powershell
.\.venv\Scripts\streamlit.exe run app.py
```

---

## 7. Keterbatasan & Catatan Asumsi
1. **Cakupan Kalender:** Dataset mencakup 6 bulan (`Januari–Juni 2023`), sehingga pola musiman tahunan belum dapat dimodelkan.
2. **Asumsi Parameter Inventori:** Nilai *lead time*, *review period*, *service level*, umur simpan *Bakery* ($S=2$ hari), serta biaya relatif kekurangan/kelebihan stok ditetapkan sebagai asumsi operasional di [`config.yaml`](config.yaml).
3. **Volatilitas Kategori *Intermittent*:** Lima kategori bervolume kecil memiliki proporsi hari nol yang tinggi (26%–70%), sehingga ditangani menggunakan fungsi *loss* khusus (*Poisson* / *Tweedie*) dan *safety stock* berbasis residual CV per seri.
