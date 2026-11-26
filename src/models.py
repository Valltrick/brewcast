"""The 9 forecasting methods with a uniform fit(train_df) / predict(test_df) interface.

train_df: rows of the feature panel (date, store_location, product_category, qty, features) up to the fold origin.
test_df : rows to forecast (same columns without qty). Returns an array aligned with test_df rows, clipped at 0.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from statsmodels.tsa.holtwinters import Holt, SimpleExpSmoothing
from statsmodels.tsa.statespace.sarimax import SARIMAX
from xgboost import XGBRegressor

from src.data import SERIES_KEYS, TARGET
from src.features import CATEGORICAL_FEATURES, lag_feature_names, numeric_feature_names


class BaseForecaster:
    name = "Base"

    def fit(self, train: pd.DataFrame) -> "BaseForecaster":
        raise NotImplementedError

    def predict(self, test: pd.DataFrame) -> np.ndarray:
        raise NotImplementedError


# ---------------------------------------------------------------- per-series methods
class _PerSeriesForecaster(BaseForecaster):
    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.n_fallback_ = 0

    def fit(self, train: pd.DataFrame):
        train = train.sort_values("date")
        self.last_date_ = train["date"].max()
        self.histories_ = {
            key: g[TARGET].to_numpy(dtype=float) for key, g in train.groupby(SERIES_KEYS, sort=False)
        }
        self.n_fallback_ = 0
        return self

    def _forecast_series(self, y: np.ndarray, h: int) -> np.ndarray:
        raise NotImplementedError

    def predict(self, test: pd.DataFrame) -> np.ndarray:
        out = np.full(len(test), np.nan)
        for key, idx in test.groupby(SERIES_KEYS, sort=False).indices.items():
            steps = (test["date"].iloc[idx] - self.last_date_).dt.days.to_numpy()
            if steps.min() < 1:
                raise ValueError("Tanggal uji harus setelah data latih")
            fc = np.asarray(self._forecast_series(self.histories_[key], int(steps.max())), float)
            if not np.all(np.isfinite(fc)):
                self.n_fallback_ += 1
                fc = _seasonal_naive(self.histories_[key], int(steps.max()), self.cfg["models"]["seasonal_period"])
            out[idx] = fc[steps - 1]
        return np.clip(out, 0, None)


def _seasonal_naive(y: np.ndarray, h: int, m: int) -> np.ndarray:
    return np.array([y[len(y) - m + (i % m)] for i in range(h)], float)


class NaiveForecaster(_PerSeriesForecaster):
    name = "Naive"

    def _forecast_series(self, y, h):
        return np.repeat(y[-1], h)


class SeasonalNaiveForecaster(_PerSeriesForecaster):
    name = "SeasonalNaive"

    def _forecast_series(self, y, h):
        return _seasonal_naive(y, h, self.cfg["models"]["seasonal_period"])


class MovingAverageForecaster(_PerSeriesForecaster):
    name = "MovingAverage"

    def _forecast_series(self, y, h):
        return np.repeat(y[-self.cfg["models"]["moving_average_window"]:].mean(), h)


class ExponentialSmoothingForecaster(_PerSeriesForecaster):
    """Holt (additive trend, no seasonality) or SES."""

    name = "ExponentialSmoothing"

    def __init__(self, cfg: dict, variant: str = "holt"):
        super().__init__(cfg)
        if variant not in ("holt", "ses"):
            raise ValueError(variant)
        self.variant = variant

    def _forecast_series(self, y, h):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                if self.variant == "holt":
                    res = Holt(y, initialization_method="estimated").fit(optimized=True)
                else:
                    res = SimpleExpSmoothing(y, initialization_method="estimated").fit(optimized=True)
                return res.forecast(h)
            except Exception:
                return np.full(h, np.nan)  # -> seasonal naive fallback (counted)


class SARIMAForecaster(_PerSeriesForecaster):
    name = "SARIMA"

    def __init__(self, cfg: dict, order=(1, 0, 1), seasonal_order=(1, 0, 1, 7)):
        super().__init__(cfg)
        self.order = tuple(order)
        self.seasonal_order = tuple(seasonal_order)

    def _forecast_series(self, y, h):
        return sarima_forecast(y, h, self.order, self.seasonal_order)


def sarima_forecast(y: np.ndarray, h: int, order, seasonal_order) -> np.ndarray:
    if np.all(y == y[0]):
        return np.repeat(y[0], h)  # constant series: SARIMA is undefined, forecast the constant
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            res = SARIMAX(y, order=tuple(order), seasonal_order=tuple(seasonal_order)).fit(disp=False)
            return res.forecast(h)
        except Exception:
            return np.full(h, np.nan)


# ---------------------------------------------------------------- global ML methods
class _GlobalMLForecaster(BaseForecaster):
    one_hot = True

    def __init__(self, cfg: dict, params: dict | None = None):
        self.cfg = cfg
        self.params = dict(params or {})
        self.numeric_cols = numeric_feature_names(cfg)
        self.lag_cols = lag_feature_names(cfg)

    def _design(self, df: pd.DataFrame) -> pd.DataFrame:
        X = df[self.numeric_cols].astype(float).reset_index(drop=True)
        cats = {"store_location": self.cfg["data"]["locations"], "product_category": self.cfg["data"]["categories"]}
        if self.one_hot:
            dummies = [
                pd.get_dummies(pd.Categorical(df[c], categories=levels), prefix=c, dtype=float)
                for c, levels in cats.items()
            ]
            X = pd.concat([X, *dummies], axis=1)
        else:
            for c in CATEGORICAL_FEATURES:
                X[c] = df[c].astype(str).to_numpy()
        return X

    def _build(self):
        raise NotImplementedError

    def fit(self, train: pd.DataFrame):
        train = train.dropna(subset=self.lag_cols + [TARGET])
        self.model_ = self._build()
        self.model_.fit(self._design(train), train[TARGET].to_numpy(float))
        return self

    def predict(self, test: pd.DataFrame) -> np.ndarray:
        X = self._design(test)
        if X[self.numeric_cols].isna().any().any():
            raise ValueError("Fitur NaN pada data uji")
        return np.clip(self.model_.predict(X), 0, None)


class LinearRegressionForecaster(_GlobalMLForecaster):
    name = "LinearRegression"

    def _build(self):
        return LinearRegression(**self.params)


class RandomForestForecaster(_GlobalMLForecaster):
    name = "RandomForest"

    def _build(self):
        return RandomForestRegressor(random_state=self.cfg["random_state"], n_jobs=-1, **self.params)


class XGBoostForecaster(_GlobalMLForecaster):
    name = "XGBoost"

    def _build(self):
        return XGBRegressor(
            objective="reg:squarederror", tree_method="hist",
            random_state=self.cfg["random_state"], n_jobs=-1, **self.params,
        )


class CatBoostForecaster(_GlobalMLForecaster):
    name = "CatBoost"
    one_hot = False

    def _build(self):
        return CatBoostRegressor(
            random_seed=self.cfg["random_state"], verbose=0, allow_writing_files=False,
            cat_features=CATEGORICAL_FEATURES, **self.params,
        )


MODEL_CLASSES = {
    "Naive": NaiveForecaster,
    "SeasonalNaive": SeasonalNaiveForecaster,
    "MovingAverage": MovingAverageForecaster,
    "ExponentialSmoothing": ExponentialSmoothingForecaster,
    "LinearRegression": LinearRegressionForecaster,
    "RandomForest": RandomForestForecaster,
    "XGBoost": XGBoostForecaster,
    "CatBoost": CatBoostForecaster,
    "SARIMA": SARIMAForecaster,
}


def make_model(name: str, cfg: dict, settings: dict | None = None) -> BaseForecaster:
    """Factory. `settings` = chosen configuration per method (ML params, ES variant, SARIMA orders)."""
    settings = settings or {}
    cls = MODEL_CLASSES[name]
    if name == "ExponentialSmoothing":
        return cls(cfg, variant=settings.get("variant", "holt"))
    if name == "SARIMA":
        return cls(cfg, order=settings.get("order", (1, 0, 1)),
                   seasonal_order=settings.get("seasonal_order", (1, 0, 1, cfg["models"]["seasonal_period"])))
    if issubclass(cls, _GlobalMLForecaster):
        return cls(cfg, params=settings.get("params"))
    return cls(cfg)
