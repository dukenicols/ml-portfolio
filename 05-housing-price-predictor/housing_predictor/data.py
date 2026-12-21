"""Load and clean the California Housing Prices dataset (1990 census)."""

import os

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_PATH = os.path.join(os.path.dirname(HERE), "data", "housing.csv")

CATEGORICAL_COLUMNS = ["ocean_proximity"]
TARGET_COLUMN = "median_house_value"


def load_housing_data(path: str = DEFAULT_PATH) -> pd.DataFrame:
    return pd.read_csv(path)


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Median-impute the one column with gaps; one-hot encode the one categorical column."""
    df = df.copy()
    df["total_bedrooms"] = df["total_bedrooms"].fillna(df["total_bedrooms"].median())
    df = pd.get_dummies(df, columns=CATEGORICAL_COLUMNS, prefix="ocean")
    return df


def add_derived_features(df: pd.DataFrame) -> pd.DataFrame:
    """Per-household ratios that carry more signal than the raw totals they're built from."""
    df = df.copy()
    df["rooms_per_household"] = df["total_rooms"] / df["households"]
    df["bedrooms_per_room"] = df["total_bedrooms"] / df["total_rooms"]
    df["population_per_household"] = df["population"] / df["households"]
    return df


def build_features(df: pd.DataFrame):
    """Clean, engineer features, and split into X (feature matrix) and y (target)."""
    df = clean(df)
    df = add_derived_features(df)
    y = df[TARGET_COLUMN]
    X = df.drop(columns=[TARGET_COLUMN])
    return X, y
