---
name: BrewCast Ops
description: Sistem Pendukung Keputusan Operasional & Perencanaan Stok Coffee Shop dengan antarmuka 7-halaman BrewCast Ops
colors:
  primary: "#5E3A22"
  primary-hover: "#4A2D1A"
  sidebar-bg: "#211712"
  sidebar-active: "#4A301D"
  canvas-bg: "#F4EFE8"
  panel-bg: "#FFFFFF"
  dropzone-bg: "#FAF7F2"
  ink-primary: "#1E1611"
  ink-secondary: "#7A6D60"
  ink-sidebar: "#FAF6F0"
  ink-sidebar-muted: "#D6CBC0"
  border-card: "#EAE2D7"
  border-control: "#DDD3C5"
  bar-tan: "#C59B76"
  bar-peak: "#5E3A22"
  chart-teal: "#155E63"
  chart-rust: "#7F2B12"
  pill-teal-bg: "#DCEFEB"
  pill-teal-ink: "#1B5E55"
  pill-amber-bg: "#FBF0D1"
  pill-amber-ink: "#7D5817"
  pill-sand-bg: "#EFEAE2"
  pill-sand-ink: "#6E6257"
  pill-coral-bg: "#F8E2DA"
  pill-coral-ink: "#8B2618"
typography:
  display:
    fontFamily: "Plus Jakarta Sans, -apple-system, BlinkMacSystemFont, Segoe UI, sans-serif"
    fontSize: "1.65rem"
    fontWeight: 700
    lineHeight: 1.2
    letterSpacing: "-0.025em"
  kpi-val:
    fontFamily: "Plus Jakarta Sans, -apple-system, BlinkMacSystemFont, Segoe UI, sans-serif"
    fontSize: "1.75rem"
    fontWeight: 700
    lineHeight: 1.15
  brand-nav:
    fontFamily: "Plus Jakarta Sans, -apple-system, BlinkMacSystemFont, Segoe UI, sans-serif"
    fontSize: "1.15rem"
    fontWeight: 700
    lineHeight: 1.2
  card-title:
    fontFamily: "Plus Jakarta Sans, -apple-system, BlinkMacSystemFont, Segoe UI, sans-serif"
    fontSize: "0.98rem"
    fontWeight: 700
    lineHeight: 1.3
  body:
    fontFamily: "Plus Jakarta Sans, -apple-system, BlinkMacSystemFont, Segoe UI, sans-serif"
    fontSize: "0.88rem"
    fontWeight: 400
    lineHeight: 1.5
  caption:
    fontFamily: "Plus Jakarta Sans, -apple-system, BlinkMacSystemFont, Segoe UI, sans-serif"
    fontSize: "0.78rem"
    fontWeight: 400
    lineHeight: 1.45
rounded:
  sm: "9px"
  md: "12px"
  lg: "14px"
  pill: "999px"
spacing:
  xs: "6px"
  sm: "12px"
  md: "16px"
  lg: "22px"
---

# Design System: BrewCast Ops

## Overview
**BrewCast Ops** adalah antarmuka operasional jaringan 3 cabang coffee shop (*Astoria*, *Hell's Kitchen*, *Lower Manhattan*) dengan navigasi kiri tetap dan kanvas kerja hangat yang bersih:

- **Sidebar Navigasi Espresso Gelap (`#211712`):** Identitas `BrewCast Ops` di kiri atas, 7 tombol menu vertikal rata kiri (`Unggah data`, `Persiapan harian`, `Stok pembuka`, `Rekomendasi PO`, `Peringatan (N)`, `Ringkasan area`, `Pengaturan`) dengan *active state* `#4A301D`, serta penanda peran `Manager · {Cabang}` di kiri bawah.
- **Kanvas Utama Krem Hangat (`#F4EFE8`) & Kartu Putih Bersih (`#FFFFFF`, `border-radius: 14px`):** Setiap modul dibungkus satu permukaan kartu tunggal dengan garis tepi tipis `#EAE2D7` tanpa *nested cards*.
- **Filter Kontekstual Kanan Atas (`Cabang` & `Kategori`):** Tersedia langsung di baris judul halaman operasional (`Persiapan harian`, `Rekomendasi PO`, `Stok pembuka`, `Peringatan`).
- **Sistem Status & Warna Semantik:**
  - *Aman / Lulus / Selesai:* Teal lembut (`#DCEFEB` / `#1B5E55`) dan bar teal tua (`#155E63` untuk WAPE < 20%).
  - *Tinjau / Berjalan:* Kuning hangat (`#FBF0D1` / `#7D5817`).
  - *Kritis / Habis / Di atas target:* Koral lembut (`#F8E2DA` / `#8B2618`) dan merah bata tua (`#7F2B12`).
  - *Aksi Utama & Kartu Highlight PO:* Espresso pekat (`#5E3A22`) dengan teks putih kontras tinggi.
