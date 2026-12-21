"""Baseline and model definitions, plus the shared evaluation metrics."""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.preprocessing import StandardScaler


def evaluate(y_true, y_pred) -> dict:
    return {
        "mae": mean_absolute_error(y_true, y_pred),
        "rmse": root_mean_squared_error(y_true, y_pred),
        "r2": r2_score(y_true, y_pred),
    }


def baseline_predict(y_train: pd.Series, n_test: int) -> np.ndarray:
    """Predict the training-set mean for every test row — the floor any real model must beat."""
    return np.full(n_test, y_train.mean())


MODELS = {
    "linear_regression": lambda: LinearRegression(),
    "ridge": lambda: Ridge(alpha=1.0, random_state=42),
    "random_forest": lambda: RandomForestRegressor(n_estimators=200, max_depth=None, random_state=42, n_jobs=-1),
}


def fit_and_scale(X_train: pd.DataFrame, X_test: pd.DataFrame):
    """Linear models need scaled inputs; the random forest doesn't but scaling it is harmless."""
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    return X_train_scaled, X_test_scaled
