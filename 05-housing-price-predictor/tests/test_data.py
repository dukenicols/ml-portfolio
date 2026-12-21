import pandas as pd

from housing_predictor.data import build_features, clean, load_housing_data


def test_load_housing_data_shape():
    df = load_housing_data()
    assert df.shape == (20640, 10)
    assert "median_house_value" in df.columns


def test_clean_fills_missing_and_one_hot_encodes():
    df = load_housing_data()
    assert df["total_bedrooms"].isna().sum() > 0

    cleaned = clean(df)
    assert cleaned.isna().sum().sum() == 0
    assert "ocean_proximity" not in cleaned.columns
    assert any(col.startswith("ocean_") for col in cleaned.columns)


def test_clean_imputes_with_median():
    df = pd.DataFrame({
        "total_bedrooms": [1.0, 2.0, None, 4.0],
        "ocean_proximity": ["INLAND", "INLAND", "INLAND", "INLAND"],
    })
    cleaned = clean(df)
    assert cleaned["total_bedrooms"].iloc[2] == 2.0  # median of [1, 2, 4]


def test_build_features_splits_x_and_y():
    df = load_housing_data()
    X, y = build_features(df)
    assert len(X) == len(y) == len(df)
    assert "median_house_value" not in X.columns
    assert y.name == "median_house_value"
    assert "rooms_per_household" in X.columns
    assert "bedrooms_per_room" in X.columns
    assert "population_per_household" in X.columns
