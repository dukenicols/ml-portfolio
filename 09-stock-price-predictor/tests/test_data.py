import pandas as pd

from stock_predictor.data import FEATURE_COLUMNS, build_features, chronological_split, load_stock_data


def test_load_stock_data_shape_and_order():
    df = load_stock_data()
    assert df.shape == (2305, 2)
    assert list(df.columns) == ["date", "close"]
    assert df["date"].is_monotonic_increasing


def test_build_features_shifts_target_forward():
    df = pd.DataFrame({
        "date": pd.date_range("2020-01-01", periods=15, freq="D"),
        "close": [float(i) for i in range(15)],
    })
    X, y, dates = build_features(df)
    # target at row i must equal close at row i+1
    assert (y.to_numpy() == (X["close"].to_numpy() + 1)).all()


def test_build_features_drops_warmup_rows_with_nan():
    df = load_stock_data()
    X, y, dates = build_features(df)
    assert X.isna().sum().sum() == 0
    assert y.isna().sum() == 0
    # 9 warm-up rows for the rolling(10) window + 1 row with no next-day target
    assert len(X) == len(df) - 10


def test_build_features_returns_expected_columns():
    df = load_stock_data()
    X, y, dates = build_features(df)
    assert list(X.columns) == FEATURE_COLUMNS
    assert len(X) == len(y) == len(dates)


def test_chronological_split_does_not_shuffle():
    df = load_stock_data()
    X, y, dates = build_features(df)
    X_train, X_test, y_train, y_test, dates_train, dates_test = chronological_split(X, y, dates, test_size=0.2)
    assert len(X_train) + len(X_test) == len(X)
    assert dates_train.max() < dates_test.min()
