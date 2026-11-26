"""Inventory recommendation (safety stock, reorder point, target stock), backtest of policies A vs B, prep hours."""
from __future__ import annotations

from statistics import NormalDist

import numpy as np
import pandas as pd

from src.data import SERIES_KEYS, TARGET


def z_from_service_level(service_level: float) -> float:
    return float(NormalDist().inv_cdf(service_level))


def residual_sigma(cv_preds: pd.DataFrame) -> pd.DataFrame:
    """Std of CV residuals (actual - pred) per series."""
    res = cv_preds.assign(residual=cv_preds["actual"] - cv_preds["pred"])
    return res.groupby(SERIES_KEYS)["residual"].std(ddof=1).rename("sigma").reset_index()


def compute_recommendations(forecast: pd.DataFrame, sigma: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """forecast: date, store_location, product_category, forecast (daily d-hat).

    safety_stock  = z * sigma * sqrt(L)
    reorder_point = d * L + safety_stock
    target_stock  = d * (L + R) + z * sigma * sqrt(L + R), capped by shelf life when configured.
    """
    inv = cfg["inventory"]
    z = z_from_service_level(inv["service_level"])
    R = inv["review_period_days"]
    df = forecast.merge(sigma, on=SERIES_KEYS, how="left")
    if df["sigma"].isna().any():
        raise ValueError("sigma tidak tersedia untuk sebagian seri")
    df["lead_time_days"] = df["product_category"].map(inv["lead_time_days"])
    if df["lead_time_days"].isna().any():
        raise ValueError("lead_time_days tidak lengkap di config.yaml")
    L = df["lead_time_days"]
    d = df["forecast"]
    df["safety_stock"] = z * df["sigma"] * np.sqrt(L)
    df["reorder_point"] = d * L + df["safety_stock"]
    df["target_stock"] = d * (L + R) + z * df["sigma"] * np.sqrt(L + R)
    shelf = df["product_category"].map(inv.get("shelf_life_days") or {})
    cap = d * shelf + z * df["sigma"] * np.sqrt(shelf)
    df["shelf_life_days"] = shelf
    df["capped_by_shelf_life"] = shelf.notna() & (df["target_stock"] > cap)
    df.loc[df["capped_by_shelf_life"], "target_stock"] = cap[df["capped_by_shelf_life"]]
    return df


def backtest_policies(grid: pd.DataFrame, cv_preds: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Daily simulation on CV test folds (no carry-over between days).

    A (naive): stock = mean demand of the last `naive_policy_window_days` days before the fold origin.
    B (model): stock = best-model prediction + safety stock (z * sigma * sqrt(L)), where sigma comes only
               from residuals of earlier folds (fold 1 is skipped because it has no earlier residuals).
    """
    inv = cfg["inventory"]
    z = z_from_service_level(inv["service_level"])
    window = inv["naive_policy_window_days"]
    rows = []
    folds = sorted(cv_preds["fold"].unique())
    for fold in folds[1:]:
        cur = cv_preds[cv_preds["fold"] == fold]
        origin = cur["origin"].iloc[0]
        hist = grid[(grid["date"] <= origin) & (grid["date"] > origin - pd.Timedelta(days=window))]
        naive_level = hist.groupby(SERIES_KEYS)[TARGET].mean().rename("stock_A").reset_index()
        sigma = residual_sigma(cv_preds[cv_preds["fold"] < fold])
        df = cur.merge(naive_level, on=SERIES_KEYS).merge(sigma, on=SERIES_KEYS)
        L = df["product_category"].map(inv["lead_time_days"])
        df["safety_stock"] = z * df["sigma"] * np.sqrt(L)
        df["stock_B"] = df["pred"] + df["safety_stock"]
        rows.append(df)
    sim = pd.concat(rows, ignore_index=True)
    out = []
    for policy in ["A", "B"]:
        stock = sim[f"stock_{policy}"]
        out.append(pd.DataFrame({
            "policy": policy, "fold": sim["fold"], "date": sim["date"],
            "store_location": sim["store_location"], "product_category": sim["product_category"],
            "demand": sim["actual"], "stock": stock,
            "sold": np.minimum(stock, sim["actual"]),
            "shortage": np.maximum(sim["actual"] - stock, 0),
            "excess": np.maximum(stock - sim["actual"], 0),
        }))
    return pd.concat(out, ignore_index=True)


def summarize_backtest(sim: pd.DataFrame, cfg: dict, by: list[str] | None = None) -> pd.DataFrame:
    inv = cfg["inventory"]
    keys = ["policy"] + (by or [])

    def _agg(g):
        return pd.Series({
            "fill_rate": g["sold"].sum() / g["demand"].sum() if g["demand"].sum() > 0 else np.nan,
            "stockout_days": int((g["shortage"] > 1e-9).sum()),
            "avg_excess_units": g["excess"].mean(),
            "total_shortage_units": g["shortage"].sum(),
            "total_excess_units": g["excess"].sum(),
            "relative_cost": inv["shortage_cost_per_unit"] * g["shortage"].sum()
            + inv["excess_cost_per_unit"] * g["excess"].sum(),
            "n_series_days": len(g),
        })

    return sim.groupby(keys).apply(_agg, include_groups=False).reset_index()


def peak_hours(transactions: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Peak hours per location (average units per day per hour) and recommended prep start time."""
    inv = cfg["inventory"]
    df = transactions.assign(hour=transactions["transaction_time"].map(lambda t: t.hour))
    n_days = transactions["transaction_date"].dt.normalize().nunique()
    hourly = df.groupby(["store_location", "hour"])["transaction_qty"].sum().div(n_days).rename("avg_units_per_day")
    rows = []
    for loc, g in hourly.reset_index().groupby("store_location"):
        top = g.nlargest(inv["n_peak_hours"], "avg_units_per_day").sort_values("hour")
        first_peak = int(top["hour"].min())
        rows.append({
            "store_location": loc,
            "peak_hours": ", ".join(f"{h:02d}:00" for h in top["hour"]),
            "peak_avg_units_per_day": round(float(top["avg_units_per_day"].mean()), 1),
            "open_hour": int(g["hour"].min()),
            "recommended_prep_start": f"{max(first_peak - inv['prep_lead_hours'], 0):02d}:00",
        })
    return pd.DataFrame(rows)
