"""Linear regression from first principles: normal equation and batch gradient descent.

Both solve the same objective, mean squared error over Xw + b = y, and both
expose the same sklearn-shaped API (fit/predict/score) so they drop in next to
sklearn.linear_model.LinearRegression for comparison.
"""
from __future__ import annotations

import numpy as np


class LinearRegressionScratch:
    def __init__(self, method: str = "normal_equation", lr: float = 0.1, n_iter: int = 2000):
        if method not in ("normal_equation", "gradient_descent"):
            raise ValueError(f"unknown method: {method}")
        self.method = method
        self.lr = lr
        self.n_iter = n_iter
        self.coef_: np.ndarray | None = None
        self.intercept_: float = 0.0
        self.loss_history_: list[float] = []

    def fit(self, X: np.ndarray, y: np.ndarray) -> "LinearRegressionScratch":
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        if self.method == "normal_equation":
            self._fit_normal_equation(X, y)
        else:
            self._fit_gradient_descent(X, y)
        return self

    def _fit_normal_equation(self, X: np.ndarray, y: np.ndarray) -> None:
        # Closed form: w = (X_b^T X_b)^-1 X_b^T y, with a bias column of 1s folded in.
        X_b = np.hstack([np.ones((X.shape[0], 1)), X])
        # pinv instead of a plain inverse: X_b^T X_b is singular/ill-conditioned
        # whenever features are collinear, which this dataset's own EDA flagged.
        theta = np.linalg.pinv(X_b.T @ X_b) @ X_b.T @ y
        self.intercept_ = float(theta[0])
        self.coef_ = theta[1:]

    def _fit_gradient_descent(self, X: np.ndarray, y: np.ndarray) -> None:
        n_samples, n_features = X.shape
        w = np.zeros(n_features)
        b = 0.0
        self.loss_history_ = []
        for _ in range(self.n_iter):
            y_pred = X @ w + b
            error = y_pred - y
            loss = float(np.mean(error**2))
            self.loss_history_.append(loss)
            grad_w = (2.0 / n_samples) * (X.T @ error)
            grad_b = (2.0 / n_samples) * np.sum(error)
            w -= self.lr * grad_w
            b -= self.lr * grad_b
        self.coef_ = w
        self.intercept_ = float(b)

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.coef_ is None:
            raise RuntimeError("call fit() before predict()")
        return np.asarray(X, dtype=float) @ self.coef_ + self.intercept_

    def score(self, X: np.ndarray, y: np.ndarray) -> float:
        """R^2: 1 - SS_res / SS_tot."""
        y = np.asarray(y, dtype=float)
        y_pred = self.predict(X)
        ss_res = float(np.sum((y - y_pred) ** 2))
        ss_tot = float(np.sum((y - np.mean(y)) ** 2))
        return 1.0 - ss_res / ss_tot


def mean_squared_error(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean((np.asarray(y_true, dtype=float) - np.asarray(y_pred, dtype=float)) ** 2))
