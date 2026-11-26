from src.data import SERIES_KEYS, validate_grid, validate_transactions


def test_raw_data_matches_readme(transactions, cfg):
    summary = validate_transactions(transactions, cfg)
    print("\nringkasan data mentah:", summary)
    assert summary["n_rows"] == 149_116


def test_grid_complete_no_nan(grid, cfg):
    result = validate_grid(grid, cfg)
    print("\nvalidasi grid:", result)
    assert len(grid) == 4_887 == 181 * 3 * 9
    assert grid.isna().sum().sum() == 0
    assert grid.duplicated(["date", *SERIES_KEYS]).sum() == 0
    assert grid.groupby(SERIES_KEYS)["date"].nunique().eq(181).all()


def test_missing_days_filled_with_zero(grid, transactions):
    observed = (
        transactions.assign(date=transactions["transaction_date"].dt.normalize())
        [["date", *SERIES_KEYS]].drop_duplicates()
    )
    merged = grid.merge(observed.assign(seen=True), on=["date", *SERIES_KEYS], how="left")
    unseen = merged["seen"].isna()
    print(f"\nkombinasi teramati: {len(observed)}, sel diisi 0: {int(unseen.sum())}")
    assert (merged.loc[unseen, "qty"] == 0).all()
    assert grid["qty"].sum() == transactions["transaction_qty"].sum()
