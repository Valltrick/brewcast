"""Leakage tests: every lag/rolling feature at day t may only use qty up to day t-7."""
import copy

import numpy as np
import pandas as pd
import pytest

from src.data import SERIES_KEYS
from src.features import build_features, extend_with_future, lag_feature_names, lag_feature_specs


def test_all_configured_shifts_at_least_7(cfg):
    specs = lag_feature_specs(cfg)
    assert specs, "tidak ada fitur lag/rolling"
    for s in specs:
        assert s["shift"] >= 7, s
    print("\nfitur lag/rolling:", [(s["name"], s["shift"]) for s in specs])


def test_shift_below_7_is_rejected(grid, cfg):
    bad = copy.deepcopy(cfg)
    bad["features"]["lags"] = [1, 7]
    with pytest.raises(ValueError):
        build_features(grid, bad)


def test_lag_values_match_definition(grid, cfg):
    feats = build_features(grid, cfg)
    for _, g in feats.groupby(SERIES_KEYS):
        y = g["qty"].to_numpy(float)
        np.testing.assert_allclose(g["lag_7"].to_numpy()[7:], y[:-7])
        np.testing.assert_allclose(g["lag_14"].to_numpy()[14:], y[:-14])
        r7 = g["roll_mean_7_shift7"].to_numpy()
        r14 = g["roll_mean_14_shift7"].to_numpy()
        for t in range(20, len(y)):
            assert r7[t] == pytest.approx(y[t - 13:t - 6].mean())
            assert r14[t] == pytest.approx(y[t - 20:t - 6].mean())


@pytest.mark.parametrize("cut_day", [30, 84, 120, 175])
def test_features_unchanged_when_future_is_perturbed(grid, cfg, cut_day):
    """Perturb qty on days >= t-6; features at day t (and earlier) must not change."""
    names = lag_feature_names(cfg)
    base = build_features(grid, cfg)
    t_date = pd.Timestamp(cfg["data"]["start_date"]) + pd.Timedelta(days=cut_day)
    perturbed = grid.copy()
    mask = perturbed["date"] >= t_date - pd.Timedelta(days=6)
    rng = np.random.default_rng(cfg["random_state"])
    perturbed.loc[mask, "qty"] = rng.integers(1000, 5000, mask.sum())
    pert = build_features(perturbed, cfg)
    keep = base["date"] <= t_date
    pd.testing.assert_frame_equal(base.loc[keep, names], pert.loc[keep, names])


def test_future_rows_have_features(grid, cfg):
    ext = build_features(extend_with_future(grid, cfg["cv"]["horizon"]), cfg)
    future = ext[ext["date"] > grid["date"].max()]
    assert len(future) == 27 * 7
    assert future[lag_feature_names(cfg)].notna().all().all()
