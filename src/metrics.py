"""Evaluation metrics: MAE, RMSE, WAPE, Bias, and summary / best-model selection."""
from __future__ import annotations

import numpy as np
import pandas as pd

METRICS = ["MAE", "RMSE", "WAPE", "Bias"]


def mae(actual, pred) -> float:
    return float(np.mean(np.abs(np.asarray(pred, float) - np.asarray(actual, float))))


def rmse(actual, pred) -> float:
    return float(np.sqrt(np.mean((np.asarray(pred, float) - np.asarray(actual, float)) ** 2)))


def wape(actual, pred) -> float:
    """sum|e| / sum(actual). NaN when sum(actual) == 0."""
    actual = np.asarray(actual, float)
    denom = actual.sum()
    if denom == 0:
        return float("nan")
    return float(np.abs(np.asarray(pred, float) - actual).sum() / denom)


def bias(actual, pred) -> float:
    """Mean of (pred - actual); positive = over-forecast."""
    return float(np.mean(np.asarray(pred, float) - np.asarray(actual, float)))


def compute_metrics(actual, pred) -> dict:
    return {"MAE": mae(actual, pred), "RMSE": rmse(actual, pred), "WAPE": wape(actual, pred), "Bias": bias(actual, pred)}


def fold_metrics(preds: pd.DataFrame, group_col: str | None = None) -> pd.DataFrame:
    """Metrics per (method, fold[, group]) from a CV prediction table with columns actual, pred."""
    keys = ["method", "fold"] + ([group_col] if group_col else [])
    rows = []
    for key, g in preds.groupby(keys, sort=False):
        rows.append({**dict(zip(keys, key)), **compute_metrics(g["actual"], g["pred"])})
    return pd.DataFrame(rows)


def summarize(preds: pd.DataFrame) -> pd.DataFrame:
    """Mean and std over folds for (a) aggregate, (b) per location, (c) per category."""
    parts = []
    for level, col in [("agregat", None), ("lokasi", "store_location"), ("kategori", "product_category")]:
        fm = fold_metrics(preds, col)
        if col is None:
            fm["group"] = "Semua seri"
        else:
            fm = fm.rename(columns={col: "group"})
        agg = fm.groupby(["method", "group"], sort=False)[METRICS].agg(["mean", "std"])
        agg.columns = [f"{m}_{s}" for m, s in agg.columns]
        agg["n_folds"] = fm.groupby(["method", "group"], sort=False)["fold"].nunique()
        agg = agg.reset_index()
        agg.insert(0, "level", level)
        parts.append(agg)
    return pd.concat(parts, ignore_index=True)


def select_best_model(summary: pd.DataFrame, complexity_order: list[str]) -> dict:
    """README section 5: lowest mean CV WAPE (aggregate). If gap to rank 2 < 1 std (of the best), pick the simpler one."""
    agg = summary[summary["level"] == "agregat"].sort_values("WAPE_mean").reset_index(drop=True)
    first, second = agg.iloc[0], agg.iloc[1]
    gap = float(second["WAPE_mean"] - first["WAPE_mean"])
    std_best = float(first["WAPE_std"])
    not_significant = gap < std_best
    if not_significant:
        rank = {m: i for i, m in enumerate(complexity_order)}
        chosen = min([first["method"], second["method"]], key=lambda m: rank[m])
    else:
        chosen = first["method"]
    return {
        "rank1": first["method"],
        "rank2": second["method"],
        "rank1_wape_mean": float(first["WAPE_mean"]),
        "rank1_wape_std": std_best,
        "rank2_wape_mean": float(second["WAPE_mean"]),
        "gap": gap,
        "not_significant": bool(not_significant),
        "best_method": chosen,
        "ranking": agg[["method", "WAPE_mean", "WAPE_std"]].to_dict("records"),
    }
