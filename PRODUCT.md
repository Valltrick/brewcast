# Product

<!-- impeccable:product-schema 1 -->

## Platform

web

## Users
Manajer Operasional Jaringan Coffee Shop dan Kepala Barista di 3 lokasi cabang New York (**Astoria**, **Hell's Kitchen**, dan **Lower Manhattan**). Mereka menggunakan dashboard ini setiap pagi dan awal pekan untuk merencanakan pesanan pengisian ulang stok (*restock* / *Purchase Order*) 7 hari ke depan, mencegah pembusukan produk umur simpan pendek (*Bakery*), serta mengatur jadwal mulai persiapan dapur sebelum jam sibuk (*rush hour*).

## Product Purpose
**BrewCast — Sistem Prediksi Permintaan & Rekomendasi Persediaan Coffee Shop** adalah *Decision Support System* (DSS) berbasis web (Streamlit) yang mentransformasikan prediksi permintaan harian bebas *data leakage* menjadi keputusan inventori operasional yang siap dieksekusi: berapa unit yang harus dipesan per kategori dan cabang, kapan batas *Reorder Point* (ROP) tercapai, kapan target stok harus dipangkas karena umur simpan (*shelf-life cap*), dan jam berapa persiapan barista harus dimulai.

## Positioning
Menggabungkan **27 fitur bebas kebocoran (*shift >= 7*) dengan *Target Detrending* di atas tren $\text{EWMA}_7$ (`ewm_7_s7`)** serta **kalkulator stok pengaman dinamis berbatas umur simpan ($S=2$ hari untuk *Bakery*)**, yang dipilih melalui benchmark terpadu *apples-to-apples* atas **21 arsitektur model dari 3 notebook kelompok** (`682024080`, `682024010`, `682024012/v2`) menggunakan 13-Fold Rolling-Origin Expanding-Window Cross-Validation.

## Operating Context
- **Siklus Pemesanan & Persediaan:** Pemesanan dilakukan dengan waktu tunggu (*lead time* $L$) yang berbeda per kategori: 1 hari untuk *Bakery* (umur simpan $S=2$ hari), 2 hari untuk minuman utama (*Coffee*, *Tea*, *Drinking Chocolate*, *Flavours*), dan 7 hari untuk produk kemasan/biji (*Coffee beans*, *Loose Tea*, *Packaged Chocolate*, *Branded*), dengan periode tinjau $R=1$ hari.
- **Operasional Harian Cabang:** Jam operasional toko berlangsung pukul 06:00–20:00 dengan lonjakan tajam (*rush hour*) pukul 07:00–10:00 pagi; persiapan dapur (*barista prep*) dijadwalkan dimulai 1 jam sebelum 3 jam puncak.
- **Simulasi *What-If*:** Manajer menguji tingkat layanan (*Service Level* 85%–99%, default 95% / $z=1,645$), memilih mesin model (*Primary* vs *Fast*), dan memasukkan stok gudang saat ini untuk mengunduh draf *Purchase Order* (CSV).

## Capabilities and Constraints
- **Tiga Mesin Inferensi Terlatih (`models/brewcast_ops_v2_bundle.joblib`):**
  1. `Segmented_Regime_Hybrid` (Model Produksi Utama — gabungan 4 model: *Detrended XGBoost*, *Detrended RF*, dan *HistGB Poisson* pada 4 kategori padat + *HistGB Poisson* & *XGBoost Tweedie* pada 5 kategori *intermittent*, WAPE **18,35% ± 2,05%**, MAE **9,72**).
  2. `Ensemble_Detrend_Poisson` (Alternatif Global — WAPE **18,80% ± 1,44%**).
  3. `Detrended_XGBoost` (Mode Cepat — WAPE **19,22% ± 1,21%**).
- **Rumus Persediaan (`src/inventory.py` & `config.yaml`):**
  - $\text{Safety Stock (SS)} = z \cdot \sigma \cdot \sqrt{L}$
  - $\text{Reorder Point (ROP)} = \hat{d} \cdot L + \text{SS}$
  - $\text{Target Stock} = \min\left(\hat{d} \cdot (L + R) + z \cdot \sigma \cdot \sqrt{L + R},\; \hat{d} \cdot S + z \cdot \sigma \cdot \sqrt{S}\right)$
  - $\text{Rekomendasi Order (PO)} = \max\left(0,\; \lceil\text{Target Stock}\rceil - \text{Stok Gudang Saat Ini}\right)$
- **Empat Tab Fungsional:**
  1. *Tab 1:* Perencanaan Stok 7 Hari (`01–07 Juli 2023`), KPI Cards, grafik $\hat{d}$ vs ROP vs Target Stock, matriks 27 seri $\times$ 7 hari, peringatan *Shelf-Life Cap* *Bakery*, dan ekspor CSV PO.
  2. *Tab 2:* Jadwal Jam Persiapan Barista & *Rush Hour* per Cabang (06:00–20:00), rekomendasi jam mulai *prep*, dan kalkulator kuota sajian per jam (pendekatan notebook `682024010`).
  3. *Tab 3:* Simulasi *Backtest* Kebijakan Persediaan (Kebijakan A Naif 28 Hari vs Kebijakan B Model AI + *Safety Stock* pada 2.268 seri-hari).
  4. *Tab 4:* Arena Perbandingan 21 Model Kelompok (*Leaderboard* WAPE, MAE, RMSE, $R^2$, Bias, Runtime, serta alasan metodologis pemilihan model).
- **Batasan Data:** Data historis mencakup 1 Januari – 30 Juni 2023 (149.116 transaksi, 181 hari, 3 cabang, 9 kategori = 4.887 baris grid harian). Seluruh antarmuka berbahasa Indonesia.

## Brand Commitments
- **Nama Produk:** BrewCast — Sistem Prediksi Permintaan & Rekomendasi Persediaan Coffee Shop.
- **Identitas & Bahasa:** Bahasa Indonesia profesional dengan estetika *Specialty Coffee Roastery & Operations Control* yang bersih, tajam, dan mudah dipindai.

## Evidence on Hand
- Data transaksi mentah: `Coffee Shop Sales.xlsx` (149.116 baris, *read-only*) & cache `data/processed/transactions.pkl`.
- Grid harian lengkap: `data/processed/daily_grid.csv` (4.887 baris).
- Artefak model deployment: `models/best_deployment_model.joblib`.
- Hasil prediksi 7 hari: `reports/deployment_forecast_7d.csv`.
- Hasil simulasi *backtest*: `data/processed/backtest_simulasi.csv`.
- Hasil benchmark 21 model kelompok: `reports/comparison_all_group_models.csv`.

## Product Principles
1. **Keputusan Operasional di Atas Angka Mentah:** Setiap prediksi ($\hat{d}$) harus langsung diterjemahkan menjadi jumlah *restock* bersih, titik pesan ulang (ROP), dan batas umur simpan yang siap dieksekusi manajer toko.
2. **Bebas Kebocoran Data (*Strict Anti-Leakage*):** Seluruh fitur historis wajib menggunakan `shift >= 7` agar proyeksi 7 hari ke depan jujur secara ilmiah dan tidak menggunakan informasi masa depan.
3. **Keseimbangan Ketersediaan & Pencegahan *Waste*:** Stok pengaman melindungi dari *stockout* saat *rush hour*, sementara *shelf-life cap* ($S=2$ hari) mencegah penumpukan produk *Bakery* yang mudah basi.
4. **Transparansi Bukti Ilmiah:** Keputusan pemilihan model produksi didukung bukti terbuka dari komparasi 21 model anggota kelompok dan simulasi *backtest* nyata.
