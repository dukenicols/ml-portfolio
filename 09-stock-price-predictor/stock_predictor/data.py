"""Load AAPL daily closing prices and build next-day-prediction features."""

import os

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_PATH = os.path.join(os.path.dirname(HERE), "data", "aapl.csv")

FEATURE_COLUMNS = ["close", "lag_1", "lag_2", "rolling_mean_5", "rolling_mean_10", "rolling_std_5"]
TARGET_COLUMN = "target"


def load_stock_data(path: str = DEFAULT_PATH) -> pd.DataFrame:
    df = pd.read_csv(path, parse_dates=["date"])
    return df.sort_values("date").reset_index(drop=True)


def build_features(df: pd.DataFrame):
    """Lag/rolling features from info available at the end of day *i*, target is day *i+1*'s close.

    `close` (today's close) is itself a feature: it's what the naive
    "tomorrow = today" baseline predicts from, and any real model has to
    beat it using the same information plus the lagged/rolling columns.
    """
    df = df.copy()
    df[TARGET_COLUMN] = df["close"].shift(-1)
    df["lag_1"] = df["close"].shift(1)
    df["lag_2"] = df["close"].shift(2)
    df["rolling_mean_5"] = df["close"].rolling(5).mean()
    df["rolling_mean_10"] = df["close"].rolling(10).mean()
    df["rolling_std_5"] = df["close"].rolling(5).std()

    df = df.dropna(subset=FEATURE_COLUMNS + [TARGET_COLUMN]).reset_index(drop=True)
    X = df[FEATURE_COLUMNS]
    y = df[TARGET_COLUMN]
    dates = df["date"]
    return X, y, dates


def chronological_split(X, y, dates, test_size: float = 0.2):
    """Time series data: split by date order, never shuffle, never peek at the future."""
    n_test = int(len(X) * test_size)
    n_train = len(X) - n_test
    X_train, X_test = X.iloc[:n_train], X.iloc[n_train:]
    y_train, y_test = y.iloc[:n_train], y.iloc[n_train:]
    dates_train, dates_test = dates.iloc[:n_train], dates.iloc[n_train:]
    return X_train, X_test, y_train, y_test, dates_train, dates_test
