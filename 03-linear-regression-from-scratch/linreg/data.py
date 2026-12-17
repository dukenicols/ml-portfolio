"""Loads the diabetes dataset (same one as 01-eda-portfolio) and standardizes it."""
from __future__ import annotations

import numpy as np
from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split


def load_diabetes_split(test_size: float = 0.2, seed: int = 0):
    data = load_diabetes()
    X, y = data.data, data.target
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=seed)

    # Standardize using train-set statistics only, so the test set stays unseen.
    mean = X_train.mean(axis=0)
    std = X_train.std(axis=0)
    std[std == 0] = 1.0
    X_train = (X_train - mean) / std
    X_test = (X_test - mean) / std

    return X_train, X_test, y_train, y_test, list(data.feature_names)
