"""
Perbandingan Terpadu Seluruh Model Kelompok (080, 010, dan 012/v2) & Seleksi Model Deployment.

Skrip ini:
1. Merangkum konteks & hasil asli dari 3 notebook kelompok:
   - UAS DS_682024080.ipynb (9 model, harian per store x product_id)
   - UAS_682024010_CoffeeShop_Regression.ipynb (10 model, per jam per store, random 80/20 split)
   - coffee_demand_forecast_v2_enhanced.ipynb (12 metode, harian per store x product_category, 13-fold CV)
2. Menjalankan benchmark apples-to-apples untuk SEMUA arsitektur model unik dari ketiga notebook
   pada dataset, fitur bebas kebocoran (shift >= 7), skema 13-Fold Rolling-Origin CV, dan metrik
   yang seragam (WAPE %, MAE, RMSE, R2, Bias, Runtime).
3. Memilih model terbaik untuk deployment berdasarkan akurasi, stabilitas antar-fold, dan kecepatan.
4. Melatih ulang model terbaik pada 100% data historis, menyimpan artefak ke
   `models/best_deployment_model.joblib`, dan menghasilkan prediksi & rekomendasi stok 7 hari ke depan.
"""
from __future__ import annotations

import time
import warnings
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import (
    AdaBoostRegressor,
    ExtraTreesRegressor,
    GradientBoostingRegressor,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.linear_model import BayesianRidge, Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.neighbors import KNeighborsRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor
from xgboost import XGBRegressor

from src.cv import make_folds, split
from src.data import SERIES_KEYS, TARGET, build_daily_grid, load_config, load_transactions
from src.features import extend_with_future
from src.inventory import compute_recommendations, residual_sigma
from src.metrics import wape

warnings.filterwarnings("ignore")

try:
    from catboost import CatBoostRegressor
    HAS_CATBOOST = True
except ImportError:
    HAS_CATBOOST = False

try:
    from lightgbm import LGBMRegressor
    HAS_LIGHTGBM = True
except ImportError:
    HAS_LIGHTGBM = False

INTERMITTENT_CATS = {"Flavours", "Coffee beans", "Loose Tea", "Branded", "Packaged Chocolate"}

RICH_NUM_COLS = [
    "t", "month", "dayofweek", "is_weekend", "day_of_month", "sin_dow", "cos_dow",
    "lag_7", "lag_14", "lag_21", "lag_28",
    "roll_mean_7_s7", "roll_mean_14_s7", "roll_mean_28_s7",
    "roll_std_7_s7", "roll_std_14_s7", "roll_std_28_s7",
    "roll_median_7_s7", "roll_max_14_s7", "roll_min_14_s7",
    "ewm_7_s7", "ewm_14_s7", "zero_rate_14_s7",
    "diff_7_14_s7", "diff_7_28_s7", "ratio_7_28_s7", "trend_proj_s7",
]


def build_rich_features(grid_df: pd.DataFrame, start_date: str) -> pd.DataFrame:
    """Bangun fitur kalender, lag, rolling, dan EWM dengan shift >= 7 (bebas data leakage)."""
    df = grid_df.sort_values([*SERIES_KEYS, "date"]).reset_index(drop=True).copy()
    start = pd.Timestamp(start_date)
    df["t"] = (df["date"] - start).dt.days
    df["month"] = df["date"].dt.month
    df["dayofweek"] = df["date"].dt.dayofweek
    df["is_weekend"] = (df["dayofweek"] >= 5).astype(int)
    df["day_of_month"] = df["date"].dt.day
    df["sin_dow"] = np.sin(2 * np.pi * df["dayofweek"] / 7.0)
    df["cos_dow"] = np.cos(2 * np.pi * df["dayofweek"] / 7.0)

    g = df.groupby(SERIES_KEYS, sort=False)[TARGET]
    for k in [7, 14, 21, 28]:
        df[f"lag_{k}"] = g.shift(k)
    for w in [7, 14, 28]:
        df[f"roll_mean_{w}_s7"] = g.transform(lambda x, w=w: x.shift(7).rolling(w, min_periods=1).mean())
        df[f"roll_std_{w}_s7"] = g.transform(lambda x, w=w: x.shift(7).rolling(w, min_periods=2).std()).fillna(0.0)
    df["roll_median_7_s7"] = g.transform(lambda x: x.shift(7).rolling(7, min_periods=1).median())
    df["roll_max_14_s7"] = g.transform(lambda x: x.shift(7).rolling(14, min_periods=1).max())
    df["roll_min_14_s7"] = g.transform(lambda x: x.shift(7).rolling(14, min_periods=1).min())
    df["ewm_7_s7"] = g.transform(lambda x: x.shift(7).ewm(span=7, min_periods=1).mean())
    df["ewm_14_s7"] = g.transform(lambda x: x.shift(7).ewm(span=14, min_periods=1).mean())
    df["zero_rate_14_s7"] = g.transform(lambda x: (x.shift(7) == 0).astype(float).rolling(14, min_periods=1).mean())

    df["diff_7_14_s7"] = df["roll_mean_7_s7"] - df["roll_mean_14_s7"]
    df["diff_7_28_s7"] = df["roll_mean_7_s7"] - df["roll_mean_28_s7"]
    df["ratio_7_28_s7"] = (df["roll_mean_7_s7"] + 1.0) / (df["roll_mean_28_s7"] + 1.0)
    df["trend_proj_s7"] = np.clip(df["ewm_7_s7"] + df["diff_7_14_s7"], 0.0, None)
    return df


def make_design(df: pd.DataFrame, locations: list[str], categories: list[str]) -> pd.DataFrame:
    """Matriks fitur numerik + one-hot encoding lokasi & kategori yang konsisten."""
    X = df[RICH_NUM_COLS].astype(float).reset_index(drop=True)
    cats = {"store_location": locations, "product_category": categories}
    dummies = [
        pd.get_dummies(pd.Categorical(df[c], categories=levels), prefix=c, dtype=float)
        for c, levels in cats.items()
    ]
    return pd.concat([X, *dummies], axis=1)


def print_original_notebooks_summary() -> None:
    """Tampilkan ringkasan hasil asli masing-masing notebook kelompok sebelum benchmark terpadu."""
    print("=" * 90)
    print("BAGIAN 1: RINGKASAN HASIL ASLI MASING-MASING NOTEBOOK KELOMPOK")
    print("=" * 90)
    summary_rows = [
        {
            "Notebook": "UAS DS_682024080.ipynb",
            "Granularitas": "Harian x Lokasi x Product ID",
            "Skema Split": "Time-split (Val Mei, Test Jun)",
            "Jml Model": 9,
            "Juara Asli": "Random Forest",
            "Metrik Juara Asli": "Val WAPE 40.27% | Test WAPE 35.82%, MAE 2.54",
        },
        {
            "Notebook": "UAS_682024010_CoffeeShop_Regression.ipynb",
            "Granularitas": "Per Jam x Lokasi",
            "Skema Split": "Random Split 80/20",
            "Jml Model": 10,
            "Juara Asli": "Hist Gradient Boosting",
            "Metrik Juara Asli": "R2 0.6578 | MAE 8.91 | RMSE 12.62 | MAPE 43.09%",
        },
        {
            "Notebook": "coffee_demand_forecast_v2_enhanced.ipynb (012)",
            "Granularitas": "Harian x Lokasi x Kategori (27 seri)",
            "Skema Split": "13-Fold Rolling-Origin CV (h=7)",
            "Jml Model": 12,
            "Juara Asli": "Segmented_Regime_Hybrid",
            "Metrik Juara Asli": "WAPE 18.35% | MAE 9.72 | RMSE 17.28",
        },
    ]
    print(pd.DataFrame(summary_rows).to_string(index=False))
    print(
        "\nCatatan Metodologis: Angka MAE/RMSE asli antar notebook tidak dapat dibandingkan langsung "
        "karena skala target berbeda (per product_id vs per jam vs per kategori). "
        "Oleh karena itu, Bagian 2 melakukan benchmark APPLES-TO-APPLES pada data, split, dan metrik yang sama.\n"
    )


def evaluate_predictions(cv_df: pd.DataFrame) -> dict[str, float]:
    """Hitung metrik evaluasi agregat & per-fold dari hasil prediksi CV."""
    fold_wapes = []
    for _, g in cv_df.groupby("fold"):
        fold_wapes.append(wape(g["actual"], g["pred"]) * 100.0)
    return {
        "WAPE_mean_%": float(np.mean(fold_wapes)),
        "WAPE_std_%": float(np.std(fold_wapes, ddof=1)),
        "MAE": float(mean_absolute_error(cv_df["actual"], cv_df["pred"])),
        "RMSE": float(np.sqrt(mean_squared_error(cv_df["actual"], cv_df["pred"]))),
        "R2": float(r2_score(cv_df["actual"], cv_df["pred"])),
        "Bias": float((cv_df["pred"] - cv_df["actual"]).mean()),
    }


def main() -> None:
    print_original_notebooks_summary()

    cfg = load_config("config.yaml")
    locations = cfg["data"]["locations"]
    categories = cfg["data"]["categories"]

    # Muat data & bangun panel fitur bebas leakage
    trx = load_transactions(cfg)
    grid = build_daily_grid(trx, cfg)
    panel = build_rich_features(grid, cfg["data"]["start_date"])
    folds = make_folds(panel["date"], cfg["cv"]["min_train_days"], cfg["cv"]["horizon"], cfg["cv"]["step"])

    print("=" * 90)
    print("BAGIAN 2: BENCHMARK TERPADU (APPLES-TO-APPLES) — 13-FOLD ROLLING-ORIGIN CV")
    print(f"Dataset: Harian x Lokasi x Kategori (27 seri) | Total Fold: {len(folds)} | Uji/Model: {len(folds) * 7 * 27:,} baris")
    print("=" * 90)

    # Daftar model sklearn standar dari Notebook 080, 010, dan v2
    sklearn_models: dict[str, tuple[str, object, bool]] = {
        # (Asal Notebook, estimator, needs_scaling)
        "LinearRegression": ("080 / 010 / v2", LinearRegression(), True),
        "Ridge": ("080 / 010", Ridge(alpha=1.0), True),
        "Lasso": ("080", Lasso(alpha=0.1, max_iter=5000, random_state=42), True),
        "BayesianRidge": ("010", BayesianRidge(), True),
        "KNN (k=7)": ("010", KNeighborsRegressor(n_neighbors=7, n_jobs=-1), True),
        "DecisionTree": ("080 / 010", DecisionTreeRegressor(max_depth=8, random_state=42), False),
        "RandomForest": ("080 / 010 / v2", RandomForestRegressor(n_estimators=200, max_depth=12, min_samples_leaf=3, random_state=42, n_jobs=-1), False),
        "ExtraTrees": ("080 / 010", ExtraTreesRegressor(n_estimators=200, max_depth=12, min_samples_leaf=3, random_state=42, n_jobs=-1), False),
        "AdaBoost": ("010", AdaBoostRegressor(n_estimators=100, random_state=42), False),
        "GradientBoosting": ("080 / 010", GradientBoostingRegressor(n_estimators=150, learning_rate=0.08, max_depth=4, random_state=42), False),
        "HistGradientBoosting": ("010", HistGradientBoostingRegressor(max_iter=200, learning_rate=0.08, max_depth=6, random_state=42), False),
        "XGBoost": ("080 / v2", XGBRegressor(n_estimators=250, max_depth=5, learning_rate=0.05, subsample=0.85, colsample_bytree=0.85, random_state=42, n_jobs=-1, verbosity=0), False),
    }

    if HAS_CATBOOST:
        sklearn_models["CatBoost"] = ("v2", CatBoostRegressor(iterations=300, depth=6, learning_rate=0.08, random_seed=42, verbose=0), False)
    if HAS_LIGHTGBM:
        sklearn_models["LightGBM"] = ("080", LGBMRegressor(n_estimators=250, learning_rate=0.05, random_state=42, verbose=-1), False)

    results = []
    cv_predictions: dict[str, pd.DataFrame] = {}

    # 1) Jalankan Baselines
    for b_name in ["SeasonalNaive", "MovingAverage_7"]:
        t0 = time.perf_counter()
        rows = []
        for f in folds:
            tr, te = split(panel, f)
            te = te.reset_index(drop=True)
            last_date = tr["date"].max()
            preds = np.zeros(len(te))
            for key, idx in te.groupby(SERIES_KEYS, sort=False).indices.items():
                y = tr[(tr["store_location"] == key[0]) & (tr["product_category"] == key[1])].sort_values("date")[TARGET].to_numpy(float)
                if b_name == "SeasonalNaive":
                    steps = (te["date"].iloc[idx] - last_date).dt.days.to_numpy()
                    fc = np.array([y[len(y) - 7 + (i % 7)] for i in range(int(steps.max()))], float)
                    preds[idx] = fc[steps - 1]
                else:
                    preds[idx] = y[-7:].mean()
            rows.append(pd.DataFrame({
                "fold": f.fold, "date": te["date"], "store_location": te["store_location"],
                "product_category": te["product_category"], "actual": te[TARGET].to_numpy(float),
                "pred": np.clip(preds, 0.0, None),
            }))
        elapsed = time.perf_counter() - t0
        cv_df = pd.concat(rows, ignore_index=True)
        cv_predictions[b_name] = cv_df
        m = evaluate_predictions(cv_df)
        results.append({"Model": b_name, "Sumber": "v2 (Baseline)", **m, "Runtime_s": elapsed})
        print(f"  [Selesai] {b_name:<25s} | WAPE: {m['WAPE_mean_%']:5.2f}% | R2: {m['R2']:.4f} | {elapsed:.2f}s")

    # 2) Jalankan semua model regresi sklearn / XGB / CatBoost / LGBM
    from sklearn.base import clone
    for name, (src, est, needs_scale) in sklearn_models.items():
        t0 = time.perf_counter()
        rows = []
        for f in folds:
            tr, te = split(panel, f)
            tr_clean = tr.dropna(subset=["lag_28", TARGET]).reset_index(drop=True)
            te = te.reset_index(drop=True)
            X_tr = make_design(tr_clean, locations, categories)
            y_tr = tr_clean[TARGET].to_numpy(float)
            X_te = make_design(te, locations, categories)

            if needs_scale:
                scaler = StandardScaler()
                X_tr_arr = scaler.fit_transform(X_tr)
                X_te_arr = scaler.transform(X_te)
            else:
                X_tr_arr, X_te_arr = X_tr, X_te

            model = clone(est)
            model.fit(X_tr_arr, y_tr)
            preds = np.clip(model.predict(X_te_arr), 0.0, None)
            rows.append(pd.DataFrame({
                "fold": f.fold, "date": te["date"], "store_location": te["store_location"],
                "product_category": te["product_category"], "actual": te[TARGET].to_numpy(float),
                "pred": preds,
            }))
        elapsed = time.perf_counter() - t0
        cv_df = pd.concat(rows, ignore_index=True)
        cv_predictions[name] = cv_df
        m = evaluate_predictions(cv_df)
        results.append({"Model": name, "Sumber": src, **m, "Runtime_s": elapsed})
        print(f"  [Selesai] {name:<25s} | WAPE: {m['WAPE_mean_%']:5.2f}% | R2: {m['R2']:.4f} | {elapsed:.2f}s")

    # 3) Jalankan model khusus v2 (Detrended, Poisson, Tweedie, Ensemble, Segmented Hybrid)
    specialized = {
        "HistGB_Poisson": ("v2 (Distribusi)", "poisson"),
        "XGBoost_Tweedie": ("v2 (Distribusi)", "tweedie"),
        "Detrended_RF": ("v2 (Detrended)", "detrend_rf"),
        "Detrended_XGBoost": ("v2 (Detrended)", "detrend_xgb"),
    }
    for name, (src, kind) in specialized.items():
        t0 = time.perf_counter()
        rows = []
        for f in folds:
            tr, te = split(panel, f)
            tr_clean = tr.dropna(subset=["lag_28", TARGET]).reset_index(drop=True)
            te = te.reset_index(drop=True)
            X_tr = make_design(tr_clean, locations, categories)
            y_tr = tr_clean[TARGET].to_numpy(float)
            X_te = make_design(te, locations, categories)

            if kind == "poisson":
                m_obj = HistGradientBoostingRegressor(
                    loss="poisson", max_iter=300, learning_rate=0.05, max_depth=6, min_samples_leaf=10, random_state=42
                )
                m_obj.fit(X_tr, np.clip(y_tr, 0.0, None))
                preds = np.clip(m_obj.predict(X_te), 0.0, None)
            elif kind == "tweedie":
                m_obj = XGBRegressor(
                    objective="reg:tweedie", tweedie_variance_power=1.3,
                    n_estimators=300, max_depth=4, learning_rate=0.04,
                    subsample=0.85, colsample_bytree=0.85, tree_method="hist", random_state=42, n_jobs=-1, verbosity=0
                )
                m_obj.fit(X_tr, np.clip(y_tr, 0.0, None))
                preds = np.clip(m_obj.predict(X_te), 0.0, None)
            elif kind == "detrend_rf":
                y_res = y_tr - tr_clean["ewm_7_s7"].to_numpy(float)
                m_obj = RandomForestRegressor(n_estimators=300, max_depth=8, min_samples_leaf=5, random_state=42, n_jobs=-1)
                m_obj.fit(X_tr, y_res)
                preds = np.clip(te["ewm_7_s7"].to_numpy(float) + m_obj.predict(X_te), 0.0, None)
            else:  # detrend_xgb
                y_res = y_tr - tr_clean["ewm_7_s7"].to_numpy(float)
                m_obj = XGBRegressor(
                    n_estimators=250, max_depth=4, learning_rate=0.04,
                    subsample=0.8, colsample_bytree=0.8, reg_alpha=1.0, reg_lambda=2.0,
                    objective="reg:squarederror", tree_method="hist", random_state=42, n_jobs=-1, verbosity=0
                )
                m_obj.fit(X_tr, y_res)
                preds = np.clip(te["ewm_7_s7"].to_numpy(float) + m_obj.predict(X_te), 0.0, None)

            rows.append(pd.DataFrame({
                "fold": f.fold, "date": te["date"], "store_location": te["store_location"],
                "product_category": te["product_category"], "actual": te[TARGET].to_numpy(float),
                "pred": preds,
            }))
        elapsed = time.perf_counter() - t0
        cv_df = pd.concat(rows, ignore_index=True)
        cv_predictions[name] = cv_df
        m = evaluate_predictions(cv_df)
        results.append({"Model": name, "Sumber": src, **m, "Runtime_s": elapsed})
        print(f"  [Selesai] {name:<25s} | WAPE: {m['WAPE_mean_%']:5.2f}% | R2: {m['R2']:.4f} | {elapsed:.2f}s")

    # 4) Ensemble & Segmented Regime Hybrid (menggunakan prediksi komponen yang sudah dihitung)
    df_dxgb = cv_predictions["Detrended_XGBoost"]
    df_drf = cv_predictions["Detrended_RF"]
    df_pois = cv_predictions["HistGB_Poisson"]
    df_twee = cv_predictions["XGBoost_Tweedie"]

    ens_df = df_dxgb.copy()
    ens_df["pred"] = (df_dxgb["pred"] + df_drf["pred"] + df_pois["pred"]) / 3.0
    cv_predictions["Ensemble_Detrend_Poisson"] = ens_df
    t_ens = next(r["Runtime_s"] for r in results if r["Model"] == "Detrended_XGBoost") + \
            next(r["Runtime_s"] for r in results if r["Model"] == "Detrended_RF") + \
            next(r["Runtime_s"] for r in results if r["Model"] == "HistGB_Poisson")
    m_ens = evaluate_predictions(ens_df)
    results.append({"Model": "Ensemble_Detrend_Poisson", "Sumber": "v2 (Ensemble)", **m_ens, "Runtime_s": t_ens})

    seg_df = df_dxgb.copy()
    is_int = seg_df["product_category"].isin(INTERMITTENT_CATS).to_numpy()
    seg_df["pred"] = np.where(is_int, 0.5 * df_pois["pred"] + 0.5 * df_twee["pred"], ens_df["pred"])
    cv_predictions["Segmented_Regime_Hybrid"] = seg_df
    t_seg = t_ens + next(r["Runtime_s"] for r in results if r["Model"] == "XGBoost_Tweedie")
    m_seg = evaluate_predictions(seg_df)
    results.append({"Model": "Segmented_Regime_Hybrid", "Sumber": "v2 (Hybrid)", **m_seg, "Runtime_s": t_seg})

    # Urutkan dari WAPE terbaik
    df_res = pd.DataFrame(results).sort_values(["WAPE_mean_%", "RMSE"]).reset_index(drop=True)
    df_res.index = df_res.index + 1
    df_res.index.name = "Rank"

    reports_dir = Path("reports")
    fig_dir = reports_dir / "figures"
    models_dir = Path("models")
    reports_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)

    df_res.to_csv(reports_dir / "comparison_all_group_models.csv")

    print("\n" + "=" * 90)
    print("BAGIAN 3: TABEL PEMERINGKATAN SELURUH MODEL KELOMPOK (URUT WAPE TERKECIL)")
    print("=" * 90)
    print(df_res.round({"WAPE_mean_%": 2, "WAPE_std_%": 2, "MAE": 2, "RMSE": 2, "R2": 4, "Bias": 2, "Runtime_s": 2}).to_string())

    # Pilih pemenang keseluruhan & alternatif single-model tercepat
    best_overall = df_res.iloc[0]["Model"]
    single_models = df_res[~df_res["Model"].isin(["Ensemble_Detrend_Poisson", "Segmented_Regime_Hybrid"])]
    best_single = single_models.iloc[0]["Model"]

    print("\n" + "=" * 90)
    print("BAGIAN 4: REKOMENDASI MODEL TERBAIK UNTUK DEPLOYMENT")
    print("=" * 90)
    print(f"1. Model Akurasi Terbaik (Production Primary): {best_overall}")
    print(f"   - WAPE: {df_res.iloc[0]['WAPE_mean_%']:.2f}% ± {df_res.iloc[0]['WAPE_std_%']:.2f}% | MAE: {df_res.iloc[0]['MAE']:.2f} | RMSE: {df_res.iloc[0]['RMSE']:.2f} | R2: {df_res.iloc[0]['R2']:.4f}")
    print(f"2. Alternatif Single-Model Terbaik (Lightweight): {best_single}")
    print(f"   - WAPE: {single_models.iloc[0]['WAPE_mean_%']:.2f}% ± {single_models.iloc[0]['WAPE_std_%']:.2f}% | Runtime 13-fold: {single_models.iloc[0]['Runtime_s']:.2f}s")

    # Visualisasi 1: Perbandingan WAPE & R2 seluruh model
    plt.figure(figsize=(12, 8))
    plot_df = df_res.iloc[::-1]
    colors = ["#059669" if m == best_overall else ("#2563EB" if m == best_single else "#64748B") for m in plot_df["Model"]]
    bars = plt.barh(plot_df["Model"], plot_df["WAPE_mean_%"], xerr=plot_df["WAPE_std_%"], color=colors, alpha=0.88, capsize=3)
    plt.axvline(20.0, color="#DC2626", linestyle="--", linewidth=1.3, label="Target Error < 20% WAPE")
    plt.xlabel("WAPE (%) — Semakin Kecil Semakin Akurat")
    plt.title("Perbandingan WAPE (%) Seluruh Model Kelompok (13-Fold Rolling-Origin CV)")
    for bar, val in zip(bars, plot_df["WAPE_mean_%"]):
        plt.text(val + 0.4, bar.get_y() + bar.get_height() / 2, f"{val:.2f}%", va="center", fontsize=8.5)
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(fig_dir / "comparison_all_models_wape_r2.png", dpi=140)
    plt.close()

    # Visualisasi 2: Akurasi (WAPE) vs Kecepatan (Runtime)
    plt.figure(figsize=(10, 6))
    sns.scatterplot(data=df_res, x="Runtime_s", y="WAPE_mean_%", hue="Sumber", s=110, alpha=0.9)
    for _, row in df_res.iterrows():
        plt.text(row["Runtime_s"] * 1.02, row["WAPE_mean_%"], row["Model"], fontsize=7.5)
    plt.xlabel("Total Runtime 13-Fold CV (detik)")
    plt.ylabel("WAPE (%) — Semakin Rendah Semakin Baik")
    plt.title("Trade-off Akurasi vs Kecepatan untuk Seleksi Model Deployment")
    plt.grid(True, linestyle=":", alpha=0.5)
    plt.tight_layout()
    plt.savefig(fig_dir / "comparison_accuracy_vs_speed.png", dpi=140)
    plt.close()

    # Latih ulang model terbaik (Segmented_Regime_Hybrid) pada 100% data historis untuk deployment
    horizon = cfg["cv"]["horizon"]
    ext_panel = build_rich_features(extend_with_future(grid, horizon), cfg["data"]["start_date"])
    train_full = ext_panel[ext_panel["date"] <= grid["date"].max()].dropna(subset=["lag_28", TARGET]).reset_index(drop=True)
    future_df = ext_panel[ext_panel["date"] > grid["date"].max()].reset_index(drop=True)

    X_full = make_design(train_full, locations, categories)
    y_full = train_full[TARGET].to_numpy(float)
    y_res_full = y_full - train_full["ewm_7_s7"].to_numpy(float)
    X_fut = make_design(future_df, locations, categories)

    m_dxgb = XGBRegressor(n_estimators=250, max_depth=4, learning_rate=0.04, subsample=0.8, colsample_bytree=0.8, reg_alpha=1.0, reg_lambda=2.0, objective="reg:squarederror", tree_method="hist", random_state=42, n_jobs=-1, verbosity=0).fit(X_full, y_res_full)
    m_drf = RandomForestRegressor(n_estimators=300, max_depth=8, min_samples_leaf=5, random_state=42, n_jobs=-1).fit(X_full, y_res_full)
    m_pois = HistGradientBoostingRegressor(loss="poisson", max_iter=300, learning_rate=0.05, max_depth=6, min_samples_leaf=10, random_state=42).fit(X_full, np.clip(y_full, 0.0, None))
    m_twee = XGBRegressor(objective="reg:tweedie", tweedie_variance_power=1.3, n_estimators=300, max_depth=4, learning_rate=0.04, subsample=0.85, colsample_bytree=0.85, tree_method="hist", random_state=42, n_jobs=-1, verbosity=0).fit(X_full, np.clip(y_full, 0.0, None))

    p_dxgb = np.clip(future_df["ewm_7_s7"].to_numpy(float) + m_dxgb.predict(X_fut), 0.0, None)
    p_drf = np.clip(future_df["ewm_7_s7"].to_numpy(float) + m_drf.predict(X_fut), 0.0, None)
    p_pois = np.clip(m_pois.predict(X_fut), 0.0, None)
    p_twee = np.clip(m_twee.predict(X_fut), 0.0, None)
    p_ens = (p_dxgb + p_drf + p_pois) / 3.0

    is_fut_int = future_df["product_category"].isin(INTERMITTENT_CATS).to_numpy()
    future_df["forecast"] = np.where(is_fut_int, 0.5 * p_pois + 0.5 * p_twee, p_ens)

    sigma_df = residual_sigma(cv_predictions[best_overall])
    reco_7d = compute_recommendations(future_df[["date", *SERIES_KEYS, "forecast"]], sigma_df, cfg)
    reco_7d.round(2).to_csv(reports_dir / "deployment_forecast_7d.csv", index=False)

    deployment_bundle = {
        "selected_model": best_overall,
        "alternative_single_model": best_single,
        "feature_columns": list(X_full.columns),
        "rich_num_cols": RICH_NUM_COLS,
        "locations": locations,
        "categories": categories,
        "intermittent_cats": sorted(INTERMITTENT_CATS),
        "models": {
            "detrended_xgb": m_dxgb,
            "detrended_rf": m_drf,
            "histgb_poisson": m_pois,
            "xgb_tweedie": m_twee,
        },
        "cv_metrics": df_res.to_dict(orient="records"),
        "residual_sigma": sigma_df,
    }
    joblib.dump(deployment_bundle, models_dir / "best_deployment_model.joblib")

    print(f"\nArtefak deployment tersimpan di: {models_dir / 'best_deployment_model.joblib'}")
    print(f"Prediksi & rekomendasi stok 7 hari tersimpan di: {reports_dir / 'deployment_forecast_7d.csv'}")
    print(f"Tabel perbandingan tersimpan di: {reports_dir / 'comparison_all_group_models.csv'}")
    print(f"Grafik perbandingan tersimpan di: {fig_dir}")


if __name__ == "__main__":
    main()
