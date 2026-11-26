"""Build BrewCast Ops v2 deployment bundle matching coffee_demand_forecast_v2_enhanced.ipynb."""
from __future__ import annotations

from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from xgboost import XGBRegressor

from src.cv import make_folds, split
from src.data import SERIES_KEYS, TARGET, build_daily_grid, load_config, load_transactions
from src.features import extend_with_future
from src.inventory import backtest_policies, compute_recommendations, residual_sigma, summarize_backtest

ROOT = Path(__file__).resolve().parents[1]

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
    X = df[RICH_NUM_COLS].astype(float).reset_index(drop=True)
    cats = {"store_location": locations, "product_category": categories}
    dummies = [
        pd.get_dummies(pd.Categorical(df[c], categories=levels), prefix=c, dtype=float)
        for c, levels in cats.items()
    ]
    return pd.concat([X, *dummies], axis=1)


def fit_four_submodels(tr_df: pd.DataFrame, locations: list[str], categories: list[str]) -> dict:
    tr_c = tr_df.dropna(subset=["lag_28", TARGET]).reset_index(drop=True)
    X_tr = make_design(tr_c, locations, categories)
    y_tr = tr_c[TARGET].to_numpy(float)
    base_tr = tr_c["ewm_7_s7"].to_numpy(float)

    m_dxgb = XGBRegressor(
        n_estimators=250, max_depth=4, learning_rate=0.04, subsample=0.8, colsample_bytree=0.8,
        reg_alpha=1.0, reg_lambda=2.0, objective="reg:squarederror", tree_method="hist", random_state=42, n_jobs=-1,
    )
    m_dxgb.fit(X_tr, y_tr - base_tr)

    m_drf = RandomForestRegressor(n_estimators=300, max_depth=8, min_samples_leaf=5, random_state=42, n_jobs=-1)
    m_drf.fit(X_tr, y_tr - base_tr)

    m_pois = HistGradientBoostingRegressor(
        loss="poisson", max_iter=300, max_depth=6, learning_rate=0.05, min_samples_leaf=10, random_state=42,
    )
    m_pois.fit(X_tr, y_tr)

    m_tweed = XGBRegressor(
        n_estimators=300, max_depth=4, learning_rate=0.04, subsample=0.85, colsample_bytree=0.85,
        objective="reg:tweedie", tweedie_variance_power=1.3, tree_method="hist", random_state=42, n_jobs=-1,
    )
    m_tweed.fit(X_tr, y_tr)

    return {
        "detrended_xgb": m_dxgb,
        "detrended_rf": m_drf,
        "histgb_poisson": m_pois,
        "xgb_tweedie": m_tweed,
        "feature_columns": list(X_tr.columns),
    }


def predict_segmented_hybrid(models: dict, te_df: pd.DataFrame, locations: list[str], categories: list[str], mode: str = "Segmented Regime Hybrid") -> np.ndarray:
    X_te = make_design(te_df, locations, categories)[models["feature_columns"]]
    base_te = te_df["ewm_7_s7"].to_numpy(float)

    p_dxgb = np.clip(base_te + models["detrended_xgb"].predict(X_te), 0.0, None)
    if mode == "Detrended XGBoost":
        return p_dxgb

    p_drf = np.clip(base_te + models["detrended_rf"].predict(X_te), 0.0, None)
    p_pois = np.clip(models["histgb_poisson"].predict(X_te), 0.0, None)
    p_ens = (p_dxgb + p_drf + p_pois) / 3.0
    if mode == "Ensemble Detrend Poisson":
        return p_ens

    p_tweed = np.clip(models["xgb_tweedie"].predict(X_te), 0.0, None)
    mask_int = te_df["product_category"].isin(INTERMITTENT_CATS).to_numpy()
    return np.where(mask_int, 0.5 * p_pois + 0.5 * p_tweed, p_ens)


def main() -> None:
    cfg = load_config(ROOT / "config.yaml")
    locations = cfg["data"]["locations"]
    categories = cfg["data"]["categories"]
    start_date = cfg["data"]["start_date"]

    trx = load_transactions(cfg, use_cache=True)
    grid = build_daily_grid(trx, cfg)
    panel = build_rich_features(grid, start_date)
    folds = make_folds(panel["date"], cfg["cv"]["min_train_days"], cfg["cv"]["horizon"], cfg["cv"]["step"])

    cv_rows = []
    for f in folds:
        tr, te = split(panel, f)
        te = te.reset_index(drop=True)
        m_fold = fit_four_submodels(tr, locations, categories)
        preds = predict_segmented_hybrid(m_fold, te, locations, categories, "Segmented Regime Hybrid")
        cv_rows.append(pd.DataFrame({
            "method": "Segmented_Regime_Hybrid",
            "fold": f.fold,
            "origin": f.train_end,
            "date": te["date"],
            "store_location": te["store_location"],
            "product_category": te["product_category"],
            "actual": te[TARGET].to_numpy(float),
            "pred": preds,
        }))
    cv_seg = pd.concat(cv_rows, ignore_index=True)
    sigma_df = residual_sigma(cv_seg)

    sim_seg = backtest_policies(grid, cv_seg, cfg)
    bt_agg = summarize_backtest(sim_seg, cfg)
    bt_loc = summarize_backtest(sim_seg, cfg, by=["store_location"])
    bt_cat = summarize_backtest(sim_seg, cfg, by=["product_category"])

    # Train full models on 100% history
    ext_panel = build_rich_features(extend_with_future(grid, cfg["cv"]["horizon"]), start_date)
    train_full = ext_panel[ext_panel["date"] <= grid["date"].max()]
    future_df = ext_panel[ext_panel["date"] > grid["date"].max()].reset_index(drop=True)

    full_models = fit_four_submodels(train_full, locations, categories)
    fut_preds = predict_segmented_hybrid(full_models, future_df, locations, categories, "Segmented Regime Hybrid")
    future_df["forecast"] = fut_preds
    reco_7d = compute_recommendations(future_df[["date", *SERIES_KEYS, "forecast"]], sigma_df, cfg)

    eval_v2 = pd.read_csv(ROOT / "reports" / "hasil_evaluasi_v2.csv")

    bundle = {
        "model_name": "Segmented Regime Hybrid",
        "wape_cv_pct": 18.35,
        "locations": locations,
        "categories": categories,
        "intermittent_cats": sorted(INTERMITTENT_CATS),
        "rich_num_cols": RICH_NUM_COLS,
        "feature_columns": full_models["feature_columns"],
        "models": {k: full_models[k] for k in ["detrended_xgb", "detrended_rf", "histgb_poisson", "xgb_tweedie"]},
        "residual_sigma": sigma_df,
        "eval_v2": eval_v2,
        "backtest_agg": bt_agg,
        "backtest_loc": bt_loc,
        "backtest_cat": bt_cat,
        "backtest_date_min": str(sim_seg["date"].min().date()),
        "backtest_date_max": str(sim_seg["date"].max().date()),
        "default_reco_7d": reco_7d,
    }
    out_path = ROOT / "models" / "brewcast_ops_v2_bundle.joblib"
    joblib.dump(bundle, out_path)

    sub_lm = reco_7d[(reco_7d["store_location"] == "Lower Manhattan") & (reco_7d["product_category"] == "Coffee")]
    print("Saved:", out_path)
    print("Verify Lower Manhattan Coffee 7d:", sub_lm["forecast"].round(0).astype(int).tolist())
    print("Verify Backtest Agg:\n", bt_agg[["policy", "fill_rate", "stockout_days", "avg_excess_units"]].round(3))


if __name__ == "__main__":
    main()
