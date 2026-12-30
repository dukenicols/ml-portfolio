"""Data loaders: the scikit-learn breast-cancer dataset, and a tiny XOR toy set."""
from __future__ import annotations

import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split


def load_breast_cancer_split(test_size: float = 0.2, random_state: int = 0):
    """Binary classification: 569 samples, 30 numeric features, malignant/benign.

    Standardizes on the train split's mean/std only, then applies the same
    transform to test, so no test information leaks into the scaler.
    """
    data = load_breast_cancer()
    X, y = data.data, data.target.astype(float)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    mean = X_train.mean(axis=0)
    std = X_train.std(axis=0)
    std[std == 0] = 1.0
    X_train = (X_train - mean) / std
    X_test = (X_test - mean) / std
    return X_train, X_test, y_train, y_test, list(data.feature_names)


def xor_dataset() -> tuple[np.ndarray, np.ndarray]:
    """The four XOR points, repeated so training has more than 4 rows to batch over."""
    base_X = np.array([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])
    base_y = np.array([0.0, 1.0, 1.0, 0.0])
    X = np.tile(base_X, (20, 1))
    y = np.tile(base_y, 20)
    rng = np.random.default_rng(0)
    noise = rng.normal(scale=0.03, size=X.shape)
    return X + noise, y
