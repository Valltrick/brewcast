# PRD & Rencana Deployment — BrewCast DSS

*Product Requirements Document · Proyek Akhir Data Science · Versi 1.0 · 24 November 2026*

## 1. Ringkasan Produk

**BrewCast Ops** adalah *Decision Support System* (DSS) berbasis web untuk jaringan coffee shop dengan 3 cabang (Astoria, Hell's Kitchen, Lower Manhattan). Aplikasi mengubah hasil prediksi permintaan model juara gabungan kelompok `Segmented_Regime_Hybrid` (WAPE CV 18,35%) menjadi keputusan operasional harian: pencatatan kasir (POS), stok gudang real-time, berapa stok yang harus dipesan (PO), dan kapan barista mulai persiapan.

**Satu kalimat:** manajer cabang membuka aplikasi, memilih cabang dan kategori, lalu langsung melihat rekomendasi stok 7 hari ke depan tanpa membuka notebook.

## 2. Latar Belakang & Masalah

| Masalah | Penyebab | Dampak |
| --- | --- | --- |
| Risiko kehabisan stok (*stockout*) | Permintaan tumbuh hampir 2× dari Januari ke Juni, jam sibuk tajam pukul 07:00–10:00 | Penjualan hilang, pelanggan kecewa |
| Risiko kelebihan stok dan produk basi (*waste*) | Bakery hanya tahan 2 hari; 5 kategori kecil *intermittent* (26%–70% hari tanpa transaksi) | Biaya buang, margin turun |
| Keputusan stok berbasis perkiraan manual | Tidak ada alat yang menerjemahkan prediksi menjadi angka order | Keputusan tidak konsisten antar cabang |

## 3. Tujuan & Indikator Keberhasilan

### Tujuan Produk

1. Menyediakan rekomendasi stok 7 hari per cabang dan kategori (27 seri) dalam satu layar.
2. Menyediakan jadwal persiapan barista berdasarkan profil jam sibuk.
3. Memungkinkan manajer mengunduh *Purchase Order* (PO) siap kirim ke pemasok.

### Indikator Keberhasilan (Success Metrics)

| Kategori | Metrik | Target | Sumber |
| --- | --- | --- | --- |
| Model | WAPE rolling-origin CV | < 20% (hasil saat ini 18,35%) | `reports/comparison_all_group_models.csv` |
| Model | Bias | Mendekati 0 (hasil saat ini −0,48 unit) | CV |
| Bisnis (simulasi) | Fill rate Kebijakan B > Kebijakan A | Selisih positif | `backtest_simulasi.csv` |
| Bisnis (simulasi) | Waste rate Bakery Kebijakan B < Kebijakan A | Selisih negatif | `backtest_simulasi.csv` |
| Teknis | Waktu muat halaman awal | < 5 detik | Uji manual |
| Teknis | Waktu respons setelah ganti filter | < 2 detik | Uji manual |
| Adopsi (opsional, pasca-rilis) | Manajer yang membuka aplikasi tiap minggu | ≥ 3 dari 3 cabang | Log akses |

## 4. Pengguna & Kebutuhan

| Persona | Peran | Kebutuhan utama |
| --- | --- | --- |
| **Manajer Cabang** | Memutuskan stok dan order | Angka order jelas, bisa diunduh, ada peringatan stok kritis |
| **Supervisor Barista / Dapur** | Mengatur persiapan harian | Jam mulai *prep*, kuota sajian per jam |
| **Pemilik / Area Manager** | Memantau semua cabang | Perbandingan tren dan menu terlaris antar cabang |
| **Dosen / Penguji** (konteks akademik) | Menilai proyek | Link demo yang bisa dibuka tanpa instalasi |

### User Stories

| ID | Sebagai | Saya ingin | Agar |
| --- | --- | --- | --- |
| US-01 | Manajer cabang | memilih cabang, kategori, dan *service level* | rekomendasi sesuai kondisi cabang saya |
| US-02 | Manajer cabang | memasukkan stok gudang saat ini | sistem menghitung jumlah tambahan order |
| US-03 | Manajer cabang | mengunduh PO dalam CSV | bisa langsung dikirim ke pemasok |
| US-04 | Manajer cabang | melihat peringatan bila stok di bawah *reorder point* | tidak terlambat memesan |
| US-05 | Supervisor barista | melihat jam sibuk dan jam mulai persiapan | menjadwalkan tim dengan tepat |
| US-06 | Supervisor barista | melihat kuota sajian per jam | menyiapkan bahan sesuai perkiraan |
| US-07 | Area manager | melihat tren 60 hari terakhir disambung proyeksi 7 hari | memahami arah permintaan |
| US-08 | Area manager | melihat 12 menu terlaris per cabang | memprioritaskan alokasi bahan baku |

## 5. Ruang Lingkup

### Termasuk (In Scope)

- Aplikasi web Streamlit dengan 3 tab operasional.
- Inferensi memakai satu model terlatih (`best_deployment_model.joblib`) pada data historis 1 Jan–30 Jun 2023.
- Prediksi 7 hari ke depan (1–7 Juli 2023) untuk 27 seri (3 cabang × 9 kategori).
- Perhitungan *Safety Stock*, *Reorder Point*, *Target Stock*, dan *shelf-life cap*.
- Ekspor PO ke CSV.

### Tidak Termasuk (Out of Scope, Versi 1.0)

- Pelatihan ulang model dari dalam aplikasi.
- Integrasi langsung ke POS/ERP atau pengiriman PO otomatis ke pemasok.
- Login dan manajemen pengguna.
- Prediksi level SKU (`product_id`) di antarmuka (hanya level kategori).
- Fitur eksternal (cuaca, promosi, hari libur).

## 6. Kebutuhan Fungsional

### 6.1 Sidebar (Pengaturan Global)

| ID | Kebutuhan | Prioritas |
| --- | --- | --- |
| FR-00 | Pilihan sumber data: Data Historis Bawaan Toko atau **Upload CSV / Excel Laporan Penjualan Baru** (lengkap dengan unduh contoh template CSV) | Wajib |
| FR-01 | Pilihan cabang (3 opsi + Semua Cabang) | Wajib |
| FR-02 | Pilihan kategori (9 opsi + Semua Kategori) | Wajib |
| FR-02B | Pemilih **Tanggal Prediksi** (otomatis 7 hari ke depan atau pilih tanggal / rentang tanggal tertentu) | Wajib |
| FR-03 | *Slider service level* 85%–99%, bawaan 95% (z = 1,645) | Wajib |
| FR-04 | Input stok gudang saat ini per kategori | Wajib |
| FR-05 | Input waktu kirim pemasok (*lead time*) dengan nilai bawaan dari `config.yaml` | Sebaiknya |

### 6.2 Tab 1 — Perencanaan Stok 7 Hari & Purchase Order

| ID | Kebutuhan | Prioritas |
| --- | --- | --- |
| FR-10 | Tampilkan KPI: total prediksi 7 hari, *reorder point*, target stok, jumlah tambahan order | Wajib |
| FR-11 | Grafik garis prediksi harian vs ROP vs Target Stock | Wajib |
| FR-12 | Untuk Bakery, batasi target stok maksimum setara 2 hari (*shelf-life cap*) dan tampilkan keterangannya | Wajib |
| FR-13 | Matriks jadwal stok harian (7 hari) | Sebaiknya |
| FR-14 | Tombol **Unduh CSV PO** dengan kolom: cabang, kategori, tanggal, prediksi, target stok, stok saat ini, jumlah order | Wajib |
| FR-15 | Peringatan visual bila stok saat ini < ROP | Sebaiknya |

### 6.3 Tab 2 — Jadwal Persiapan Barista & Jam Sibuk

| ID | Kebutuhan | Prioritas |
| --- | --- | --- |
| FR-20 | Grafik profil permintaan per jam untuk cabang terpilih | Wajib |
| FR-21 | Tentukan 3 jam puncak dan tampilkan `recommended_prep_start` (1 jam sebelum puncak) | Wajib |
| FR-22 | Kalkulator kuota sajian per jam dari total prediksi harian × proporsi jam | Sebaiknya |

### 6.4 Tab 3 — Tren Penjualan & Menu Terlaris

| ID | Kebutuhan | Prioritas |
| --- | --- | --- |
| FR-30 | Grafik penjualan aktual 60 hari terakhir disambung proyeksi 7 hari dan target stok | Wajib |
| FR-31 | Tabel 12 menu terlaris cabang terpilih | Sebaiknya |

## 7. Kebutuhan Non-Fungsional

| Aspek | Kebutuhan |
| --- | --- |
| **Performa** | Model dan data dimuat sekali (`@st.cache_resource`, `@st.cache_data`); ganti filter tidak memicu pelatihan ulang |
| **Keandalan** | Pesan error jelas bila model atau data gagal dimuat; aplikasi tidak *crash* |
| **Reprodusibilitas** | Versi pustaka di `requirements.txt` dipatok (*pinned*) sama dengan lingkungan pelatihan |
| **Portabilitas** | Semua path relatif; tidak ada path lokal seperti `C:\Users\...` |
| **Keamanan** | Tidak ada kredensial di repositori; data hanya agregat penjualan tanpa data pribadi pelanggan |
| **Usability** | Bahasa Indonesia, tampilan responsif di laptop dan tablet, satuan unit dan tanggal konsisten |
| **Ukuran** | Berkas model dan data < 100 MB per berkas (batas GitHub) |

## 8. Kebutuhan Data & Model

### Input

| Artefak | Fungsi | Catatan |
| --- | --- | --- |
| `data/processed/daily_grid.csv` | Grid harian lengkap 4.887 baris (181 hari × 3 × 9) | Dipakai app, lebih cepat dari Excel 149 ribu baris |
| `models/best_deployment_model.joblib` | Bundel model ensemble terlatih pada 100% data | Berisi `Detrended_XGBoost`, `Detrended_RF`, `HistGB_Poisson` |
| `config.yaml` | *Lead time*, *service level*, umur simpan, daftar fitur | Satu sumber parameter operasional |
| `reports/deployment_forecast_7d.csv` | Prediksi 7 hari yang sudah dihitung | Cadangan bila inferensi langsung gagal |
| Sigma galat per seri | Simpangan baku residual CV untuk *safety stock* | Disimpan dalam bundel atau berkas terpisah |

### Aturan Model

- Fitur wajib bebas *leakage*: semua lag dan rolling memakai `shift >= 7` (strategi *direct*, horizon 7 hari).
- Aplikasi memakai model juara #1 hasil penggabungan eksperimen 3 anggota kelompok (`Segmented_Regime_Hybrid`), dengan `Ensemble_Detrend_Poisson` dan `Detrended_XGBoost` tersedia di menu Pengaturan.
- Prediksi negatif dipotong ke 0 sebelum dipakai untuk stok.

### Rumus yang Diimplementasikan

- Safety Stock = z · σ · √L
- Reorder Point = d̂ · L + SS
- Target Stock = min( d̂·(L+R) + z·σ·√(L+R), d̂·S + z·σ·√S )
- Tambahan Order = max(0, ceil(Target Stock) − Stok Saat Ini)

## 9. Arsitektur Deployment

### Gambaran Alur

| Lapisan | Komponen | Peran |
| --- | --- | --- |
| **Pelatihan (offline)** | Notebook dan `compare_all_models.py` | Benchmark 21 model, melatih ulang juara, menyimpan `.joblib` |
| **Penyimpanan** | Repositori GitHub | Menyimpan kode, model, dan data olahan |
| **Aplikasi (online)** | `app.py` Streamlit di Streamlit Community Cloud | Memuat model, menghitung rekomendasi, menampilkan 3 tab |
| **Logika bisnis** | `src/inventory.py`, `src/features.py` | SS, ROP, target stok, jam persiapan |
| **Pengguna** | Browser manajer, supervisor, area manager | Mengakses lewat satu tautan |

Aliran: *data historis → feature engineering → model terlatih (.joblib) → kalkulator persediaan → tampilan 3 tab → unduhan PO*.

### Pilihan Platform Hosting

| Opsi | Kelebihan | Kekurangan | Rekomendasi |
| --- | --- | --- | --- |
| Lokal (`streamlit run`) | Cepat, tanpa akun | Hanya jalan di laptop | Untuk pengembangan dan cadangan demo |
| **Streamlit Community Cloud** | Gratis, terhubung GitHub, tautan publik | Sumber daya terbatas, repositori harus bisa diakses | **Dipilih untuk UAS** |
| Hugging Face Spaces | Gratis, mendukung Docker | Setup sedikit lebih panjang | Alternatif |
| Docker + VPS / Cloud Run | Kontrol penuh, siap produksi | Biaya dan perawatan | Pengembangan lanjutan |

## 10. Rencana Deployment (Langkah Demi Langkah)

| Tahap | Aktivitas | Hasil |
| --- | --- | --- |
| 1. Persiapan repositori | Rapikan struktur folder; pastikan semua path relatif; pindahkan data yang dipakai app ke `data/processed/` | Folder siap diunggah |
| 2. Kunci dependensi | Buat `requirements.txt` dengan versi tetap: streamlit, pandas, numpy, scikit-learn, xgboost, joblib, pyyaml, plotly, openpyxl | Lingkungan bisa direproduksi |
| 3. Latih ulang artefak | Jalankan `compare_all_models.py` agar `.joblib` dibuat dengan versi pustaka yang sama dengan `requirements.txt` | Model kompatibel |
| 4. Uji lokal | `pytest -q` lalu `streamlit run app.py`; cek semua fitur di bagian 6 | Semua kebutuhan Wajib lulus |
| 5. Unggah ke GitHub | Commit dan push; cek ukuran berkas; gunakan Git LFS bila `.joblib` > 100 MB | Repositori siap |
| 6. Deploy | Di share.streamlit.io: login GitHub, pilih repositori, cabang, dan `app.py`, lalu Deploy | Tautan publik, misal `brewcast.streamlit.app` |
| 7. Uji di cloud | Buka tautan dari perangkat lain; cek waktu muat dan unduhan PO | Bukti deployment berfungsi |
| 8. Dokumentasi | Tambahkan tautan demo dan tangkapan layar ke README | Siap dikumpulkan |

### Struktur Berkas yang Harus Ada Saat Deploy

- `app.py`
- `requirements.txt`
- `config.yaml`
- `src/` (data, features, models, metrics, inventory)
- `models/best_deployment_model.joblib`
- `data/processed/daily_grid.csv`

## 11. Kriteria Penerimaan (Acceptance Criteria)

| ID | Kriteria | Cara Uji |
| --- | --- | --- |
| AC-01 | Aplikasi terbuka lewat tautan publik tanpa instalasi | Buka di browser perangkat lain |
| AC-02 | Memilih cabang dan kategori memperbarui semua grafik dan KPI | Uji ke-3 cabang dan ke-9 kategori |
| AC-03 | Target stok Bakery tidak pernah melebihi batas 2 hari | Bandingkan dengan rumus di bagian 8 |
| AC-04 | Mengubah *service level* dari 85% ke 99% menaikkan *safety stock* | Cek perubahan nilai |
| AC-05 | File CSV PO terunduh dan terbuka benar di Excel | Unduh dan buka |
| AC-06 | Angka prediksi di aplikasi sama dengan `reports/deployment_forecast_7d.csv` | Bandingkan sampel 5 seri |
| AC-07 | Tidak ada prediksi negatif atau nilai kosong di tabel | Periksa tabel |
| AC-08 | `pytest` lulus, termasuk uji anti-*leakage* | Jalankan `pytest -q` |

## 12. Pemantauan & Pemeliharaan

| Aspek | Rencana |
| --- | --- |
| **Retraining** | Latih ulang tiap minggu atau bulan saat data baru masuk dengan menjalankan `compare_all_models.py`, lalu ganti `.joblib` dan push ke GitHub |
| **Pemantauan akurasi** | Bandingkan prediksi vs aktual tiap minggu; peringatan bila WAPE mingguan > 25% |
| **Pemantauan drift** | Periksa pergeseran rata-rata dan proporsi hari nol per seri; bila bergeser jauh, latih ulang lebih awal |
| **Versioning model** | Beri nama berkas bertanggal (misal `best_deployment_model_2023-07.joblib`) dan catat metrik di `reports/` |
| **Rollback** | Simpan model versi sebelumnya; bila model baru bermasalah, kembalikan berkas lama |
| **Ketersediaan** | Streamlit Cloud dapat "tidur" bila lama tidak dibuka; siapkan demo lokal sebagai cadangan |

## 13. Risiko & Mitigasi

| Risiko | Dampak | Mitigasi |
| --- | --- | --- |
| Versi scikit-learn berbeda membuat `.joblib` gagal dimuat | Aplikasi error saat start | Patok versi di `requirements.txt` dan latih ulang artefak di versi yang sama |
| Berkas model/data terlalu besar | Gagal push ke GitHub | Kompres, kurangi kolom, atau pakai Git LFS |
| Data hanya 6 bulan | Pola musiman tahunan tidak tertangkap | Tampilkan catatan keterbatasan di aplikasi |
| Parameter inventori hanya asumsi | Rekomendasi tidak sesuai kondisi nyata | Parameter dapat diubah lewat sidebar dan `config.yaml`; validasi dengan data operasional |
| Kategori *intermittent* volatil | Stok kecil kurang akurat | Pakai loss Poisson/Tweedie dan *safety stock* berbasis residual per seri |
| Aplikasi lambat saat memuat | Pengalaman pengguna buruk | Gunakan cache; baca CSV olahan, bukan Excel mentah |

## 14. Jadwal Implementasi (Usulan)

| Minggu | Kegiatan | Keluaran |
| --- | --- | --- |
| 1 | Finalisasi PRD, rapikan repositori, kunci dependensi | `requirements.txt`, struktur final |
| 2 | Bangun `app.py` (Tab 1 dan sidebar), uji lokal | Rencana stok dan PO berfungsi |
| 3 | Bangun Tab 2 dan Tab 3, tulis uji | Tiga tab lengkap, `pytest` lulus |
| 4 | Deploy ke Streamlit Cloud, uji penerimaan, dokumentasi | Tautan publik dan README final |

## 15. Pengembangan Tahap Berikutnya (Roadmap)

- **v1.1:** login sederhana, ekspor PDF, notifikasi stok kritis.
- **v1.2:** prediksi probabilistik (kuantil 50/90/95) menggantikan z · σ.
- **v2.0:** data ≥ 12 bulan dengan fitur cuaca, promosi, dan hari libur; *hierarchical forecasting* sampai level SKU.
- **v2.1:** integrasi POS/ERP, pembaruan data otomatis, dan *retraining* terjadwal.
- **v3.0:** kontainerisasi Docker, CI/CD, dan optimasi biaya *newsvendor* per kategori.

## 16. Glosarium

| Istilah | Arti |
| --- | --- |
| **DSS** | *Decision Support System*, sistem pendukung keputusan |
| **WAPE** | *Weighted Absolute Percentage Error*, galat persentase tertimbang |
| **Safety Stock (SS)** | Stok pengaman untuk menahan ketidakpastian permintaan |
| **Reorder Point (ROP)** | Batas stok saat harus memesan ulang |
| **Lead Time (L)** | Jeda dari pemesanan sampai barang tiba |
| **Review Period (R)** | Selang waktu antar peninjauan stok |
| **Shelf-life cap** | Batas stok maksimum sesuai umur simpan produk |
| **Intermittent demand** | Permintaan yang sering nol dan muncul tidak teratur |
| **Rolling-origin CV** | Validasi silang berurutan waktu dengan data latih yang terus bertambah |
