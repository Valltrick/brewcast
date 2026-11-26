from src.cv import make_folds


def test_rolling_origin_folds(grid, cfg):
    c = cfg["cv"]
    folds = make_folds(grid["date"], c["min_train_days"], c["horizon"], c["step"])
    dates = sorted(grid["date"].unique())
    assert folds[0].train_end == dates[83] and folds[0].test_start == dates[84]
    for f in folds:
        assert f.train_end < f.test_start
        assert (f.test_end - f.test_start).days == c["horizon"] - 1
    for a, b in zip(folds, folds[1:]):
        assert (b.train_end - a.train_end).days == c["step"]
    assert folds[-1].test_end <= dates[-1]
    print(f"\njumlah fold: {len(folds)}, uji pertama {folds[0].test_start.date()}, uji terakhir {folds[-1].test_end.date()}")
