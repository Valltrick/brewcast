"""Calendar, lag and rolling features. Every lag/rolling feature uses shift >= 7 (direct strategy, no recursion)."""
from __future__ import annotations

import pandas as pd

from src.data import SERIES_KEYS, TARGET

CALENDAR_FEATURES = ["t", "month", "dayofweek", "is_weekend", "day_of_month"]
CATEGORICAL_FEATURES = list(SERIES_KEYS)


def lag_feature_specs(cfg: dict) -> list[dict]:
    """Specification of every lag/rolling feature with its shift, used for building and testing."""
    fc = cfg["features"]
    specs = [{"name": f"lag_{k}", "kind": "lag", "shift": k, "window": 1} for k in fc["lags"]]
    specs += [
        {
            "name": f"roll_mean_{w}_shift{fc['rolling_shift']}",
            "kind": "roll_mean",
            "shift": fc["rolling_shift"],
            "window": w,
        }
        for w in fc["rolling_windows"]
    ]
    return specs


def lag_feature_names(cfg: dict) -> list[str]:
    return [s["name"] for s in lag_feature_specs(cfg)]


def numeric_feature_names(cfg: dict) -> list[str]:
    return CALENDAR_FEATURES + lag_feature_names(cfg)


def add_calendar_features(df: pd.DataFrame, start_date: str) -> pd.DataFrame:
    out = df.copy()
    out["t"] = (out["date"] - pd.Timestamp(start_date)).dt.days
    out["month"] = out["date"].dt.month
    out["dayofweek"] = out["date"].dt.dayofweek
    out["is_weekend"] = (out["dayofweek"] >= 5).astype(int)
    out["day_of_month"] = out["date"].dt.day
    return out


def add_lag_features(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Add lag/rolling features per series. Raises if any configured shift is below min_shift."""
    min_shift = cfg["features"]["min_shift"]
    specs = lag_feature_specs(cfg)
    bad = [s["name"] for s in specs if s["shift"] < min_shift]
    if bad:
        raise ValueError(f"Fitur dengan shift < {min_shift}: {bad}")
    out = df.sort_values([*SERIES_KEYS, "date"]).reset_index(drop=True)
    grouped = out.groupby(SERIES_KEYS, sort=False)[TARGET]
    for s in specs:
        if s["kind"] == "lag":
            out[s["name"]] = grouped.shift(s["shift"])
        else:
            out[s["name"]] = grouped.transform(
                lambda x, sh=s["shift"], w=s["window"]: x.shift(sh).rolling(w, min_periods=w).mean()
            )
    return out


def extend_with_future(grid: pd.DataFrame, horizon: int) -> pd.DataFrame:
    """Append `horizon` future dates per series with qty = NaN (for out-of-sample forecasting)."""
    last = grid["date"].max()
    future_dates = pd.date_range(last + pd.Timedelta(days=1), periods=horizon, freq="D")
    series = grid[SERIES_KEYS].drop_duplicates()
    future = series.merge(pd.DataFrame({"date": future_dates}), how="cross")
    future[TARGET] = float("nan")
    out = pd.concat([grid, future[grid.columns]], ignore_index=True)
    return out.sort_values([*SERIES_KEYS, "date"]).reset_index(drop=True)


def build_features(grid: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Calendar + lag/rolling features on the (possibly future-extended) grid."""
    out = add_calendar_features(grid, cfg["data"]["start_date"])
    return add_lag_features(out, cfg)
