"""Load raw transactions, validate against README section 2, build the full daily grid."""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SERIES_KEYS = ["store_location", "product_category"]
TARGET = "qty"


def load_config(path: str | Path | None = None) -> dict:
    """Read config.yaml (default: project root)."""
    path = Path(path) if path else PROJECT_ROOT / "config.yaml"
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def project_path(cfg: dict, key: str) -> Path:
    """Absolute path for an entry in cfg['paths']."""
    return PROJECT_ROOT / cfg["paths"][key]


def load_transactions(cfg: dict, use_cache: bool = True) -> pd.DataFrame:
    """Load the Transactions sheet. A pickle cache is kept in data/processed (raw file is never modified)."""
    processed = project_path(cfg, "processed_dir")
    processed.mkdir(parents=True, exist_ok=True)
    cache = processed / "transactions.pkl"
    raw = project_path(cfg, "raw_data")
    if use_cache and cache.exists() and cache.stat().st_mtime >= raw.stat().st_mtime:
        return pd.read_pickle(cache)
    df = pd.read_excel(raw, sheet_name=cfg["paths"]["sheet_name"], engine="openpyxl")
    df["transaction_date"] = pd.to_datetime(df["transaction_date"])
    df.to_pickle(cache)
    return df


def validate_transactions(df: pd.DataFrame, cfg: dict) -> dict:
    """Check the raw data against README section 2. Raises ValueError on any mismatch."""
    exp = cfg["data"]["expected"]
    summary = {
        "n_rows": len(df),
        "n_missing": int(df.isna().sum().sum()),
        "columns": list(df.columns),
        "date_min": df["transaction_date"].min().date().isoformat(),
        "date_max": df["transaction_date"].max().date().isoformat(),
        "n_days": int(df["transaction_date"].dt.normalize().nunique()),
        "locations": sorted(df["store_location"].unique()),
        "categories": sorted(df["product_category"].unique()),
        "n_product_types": int(df["product_type"].nunique()),
        "n_product_details": int(df["product_detail"].nunique()),
        "time_type": type(df["transaction_time"].iloc[0]).__name__,
    }
    errors = []
    if summary["n_rows"] != exp["n_rows"]:
        errors.append(f"n_rows {summary['n_rows']} != {exp['n_rows']}")
    if summary["n_missing"] != 0:
        errors.append(f"missing values: {summary['n_missing']}")
    if summary["columns"] != exp["columns"]:
        errors.append(f"columns differ: {summary['columns']}")
    if summary["date_min"] != cfg["data"]["start_date"] or summary["date_max"] != cfg["data"]["end_date"]:
        errors.append(f"date range {summary['date_min']}..{summary['date_max']}")
    if summary["n_days"] != exp["n_days"]:
        errors.append(f"n_days {summary['n_days']} != {exp['n_days']}")
    if summary["locations"] != sorted(cfg["data"]["locations"]):
        errors.append(f"locations differ: {summary['locations']}")
    if summary["categories"] != sorted(cfg["data"]["categories"]):
        errors.append(f"categories differ: {summary['categories']}")
    if summary["n_product_types"] != exp["n_product_types"]:
        errors.append(f"product_type {summary['n_product_types']} != {exp['n_product_types']}")
    if summary["n_product_details"] != exp["n_product_details"]:
        errors.append(f"product_detail {summary['n_product_details']} != {exp['n_product_details']}")
    if summary["time_type"] != "time":
        errors.append(f"transaction_time type is {summary['time_type']}, expected datetime.time")
    if errors:
        raise ValueError("Data tidak sesuai README bagian 2: " + "; ".join(errors))
    return summary


def build_daily_grid(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Full grid date x store_location x product_category with qty; missing cells are filled with 0."""
    dates = pd.date_range(cfg["data"]["start_date"], cfg["data"]["end_date"], freq="D")
    index = pd.MultiIndex.from_product(
        [dates, cfg["data"]["locations"], cfg["data"]["categories"]],
        names=["date", *SERIES_KEYS],
    )
    daily = (
        df.assign(date=df["transaction_date"].dt.normalize())
        .groupby(["date", *SERIES_KEYS])["transaction_qty"]
        .sum()
    )
    grid = daily.reindex(index, fill_value=0).rename(TARGET).reset_index()
    grid[TARGET] = grid[TARGET].astype("int64")
    return grid.sort_values([*SERIES_KEYS, "date"]).reset_index(drop=True)


def validate_grid(grid: pd.DataFrame, cfg: dict) -> dict:
    """Validate grid shape, unique keys and absence of NaN."""
    n_days = cfg["data"]["expected"]["n_days"]
    expected_rows = n_days * len(cfg["data"]["locations"]) * len(cfg["data"]["categories"])
    result = {
        "n_rows": len(grid),
        "expected_rows": expected_rows,
        "n_duplicate_keys": int(grid.duplicated(["date", *SERIES_KEYS]).sum()),
        "n_nan": int(grid.isna().sum().sum()),
        "n_zero_cells": int((grid[TARGET] == 0).sum()),
        "n_series": int(grid.groupby(SERIES_KEYS).ngroups),
    }
    assert result["n_rows"] == expected_rows, result
    assert result["n_duplicate_keys"] == 0, result
    assert result["n_nan"] == 0, result
    return result
