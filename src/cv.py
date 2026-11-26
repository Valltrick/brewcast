"""Rolling-origin expanding-window cross-validation and small leak-free tuning on the first fold."""
from __future__ import annotations

import itertools
from dataclasses import dataclass
from typing import Callable

import numpy as np
import pandas as pd

from src.data import SERIES_KEYS, TARGET
from src.metrics import wape
from src.models import BaseForecaster, sarima_forecast


@dataclass(frozen=True)
class Fold:
    fold: int
    train_end: pd.Timestamp
    test_start: pd.Timestamp
    test_end: pd.Timestamp


def make_folds(dates, min_train_days: int, horizon: int, step: int) -> list[Fold]:
    """Expanding window: train = first `min_train_days + k*step` days, test = next `horizon` days."""
    dates = pd.DatetimeIndex(sorted(pd.unique(pd.DatetimeIndex(dates))))
    folds, k = [], 0
    while True:
        n_train = min_train_days + k * step
        if n_train + horizon > len(dates):
            break
        folds.append(Fold(k + 1, dates[n_train - 1], dates[n_train], dates[n_train + horizon - 1]))
        k += 1
    return folds


def split(panel: pd.DataFrame, fold: Fold) -> tuple[pd.DataFrame, pd.DataFrame]:
    train = panel[panel["date"] <= fold.train_end]
    test = panel[(panel["date"] >= fold.test_start) & (panel["date"] <= fold.test_end)]
    return train, test


def fit_predict(model: BaseForecaster, train: pd.DataFrame, test: pd.DataFrame) -> np.ndarray:
    """Fit on train, predict test with the target column removed (models never see test actuals)."""
    model.fit(train)
    return model.predict(test.drop(columns=[TARGET]).reset_index(drop=True))


def run_cv(model_factory: Callable[[], BaseForecaster], panel: pd.DataFrame, folds: list[Fold],
           method: str) -> pd.DataFrame:
    """Return a long table: method, fold, date, store_location, product_category, actual, pred."""
    out = []
    for f in folds:
        train, test = split(panel, f)
        test = test.reset_index(drop=True)
        model = model_factory()
        pred = fit_predict(model, train, test)
        out.append(pd.DataFrame({
            "method": method, "fold": f.fold, "origin": f.train_end, "date": test["date"],
            "store_location": test["store_location"], "product_category": test["product_category"],
            "actual": test[TARGET].to_numpy(float), "pred": pred,
            "n_fallback": getattr(model, "n_fallback_", 0),
        }))
    return pd.concat(out, ignore_index=True)


def inner_split(panel: pd.DataFrame, first_fold: Fold, horizon: int):
    """Inner validation inside the first fold's training data: the last `horizon` days."""
    train, _ = split(panel, first_fold)
    val_start = first_fold.train_end - pd.Timedelta(days=horizon - 1)
    return train[train["date"] < val_start], train[train["date"] >= val_start].reset_index(drop=True)


def tune_ml(model_factory: Callable[[dict], BaseForecaster], grid: dict, panel: pd.DataFrame,
            first_fold: Fold, horizon: int) -> tuple[dict, pd.DataFrame]:
    """Small grid search on the inner validation window (no CV test data used)."""
    inner_train, inner_val = inner_split(panel, first_fold, horizon)
    keys = list(grid)
    candidates = [dict(zip(keys, values)) for values in itertools.product(*[grid[k] for k in keys])]
    scores = []
    for params in candidates:
        pred = fit_predict(model_factory(params), inner_train, inner_val)
        scores.append(wape(inner_val[TARGET], pred))
    best = candidates[int(np.argmin(scores))]
    res = pd.DataFrame([{**{k: str(v) for k, v in p.items()}, "val_WAPE": s} for p, s in zip(candidates, scores)])
    return best, res.sort_values("val_WAPE").reset_index(drop=True)


def select_sarima_order(panel: pd.DataFrame, cfg: dict, first_fold: Fold) -> tuple[dict, pd.DataFrame]:
    """Choose one (order, seasonal_order) on 9 main series (3 location totals + Coffee/Tea per location),
    using the inner validation window of the first fold. The chosen order is then applied to all 27 series."""
    horizon = cfg["cv"]["horizon"]
    inner_train, inner_val = inner_split(panel, first_fold, horizon)
    main = {}
    for loc in cfg["data"]["locations"]:
        tr = inner_train[inner_train["store_location"] == loc].groupby("date")[TARGET].sum()
        va = inner_val[inner_val["store_location"] == loc].groupby("date")[TARGET].sum()
        main[(loc, "Total lokasi")] = (tr.to_numpy(float), va.to_numpy(float))
        for cat in cfg["models"]["sarima"]["selection_categories"]:
            m_tr = (inner_train["store_location"] == loc) & (inner_train["product_category"] == cat)
            m_va = (inner_val["store_location"] == loc) & (inner_val["product_category"] == cat)
            main[(loc, cat)] = (inner_train.loc[m_tr].sort_values("date")[TARGET].to_numpy(float),
                                inner_val.loc[m_va].sort_values("date")[TARGET].to_numpy(float))
    rows = []
    for order in cfg["models"]["sarima"]["orders"]:
        for sorder in cfg["models"]["sarima"]["seasonal_orders"]:
            abs_err, act = 0.0, 0.0
            for y_tr, y_va in main.values():
                fc = sarima_forecast(y_tr, len(y_va), order, sorder)
                if not np.all(np.isfinite(fc)):
                    abs_err = np.inf
                    break
                abs_err += np.abs(np.clip(fc, 0, None) - y_va).sum()
                act += y_va.sum()
            rows.append({"order": tuple(order), "seasonal_order": tuple(sorder), "val_WAPE": abs_err / act})
    res = pd.DataFrame(rows).sort_values("val_WAPE").reset_index(drop=True)
    best = {"order": [int(v) for v in res.loc[0, "order"]],
            "seasonal_order": [int(v) for v in res.loc[0, "seasonal_order"]]}
    return best, res
