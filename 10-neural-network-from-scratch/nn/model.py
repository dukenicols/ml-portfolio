"""A feedforward neural network from raw NumPy: forward pass, manual backprop,
full-batch gradient descent. One hidden layer, ReLU -> sigmoid, binary
cross-entropy loss. Exposes a sklearn-shaped API (fit/predict/predict_proba)
so it drops in next to sklearn.neural_network.MLPClassifier for comparison.

Unlike closed-form linear regression (03-linear-regression-from-scratch),
there's no single correct set of weights here: different random inits and
optimizers converge to different (but similarly good) solutions. So this
model isn't checked against sklearn's weights — it's checked by verifying
the backprop gradient against a numerical (finite-difference) gradient of
the same loss, which is the standard way to prove a hand-written backward
pass is actually correct.
"""
from __future__ import annotations

import numpy as np


def _sigmoid(z: np.ndarray) -> np.ndarray:
    # Clip to avoid overflow in exp() for large-magnitude logits.
    z = np.clip(z, -500, 500)
    return 1.0 / (1.0 + np.exp(-z))


def _relu(z: np.ndarray) -> np.ndarray:
    return np.maximum(0.0, z)


def binary_cross_entropy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    eps = 1e-12
    y_pred = np.clip(y_pred, eps, 1 - eps)
    return float(-np.mean(y_true * np.log(y_pred) + (1 - y_true) * np.log(1 - y_pred)))


class NeuralNetworkScratch:
    """Single-hidden-layer binary classifier: X -> Linear -> ReLU -> Linear -> Sigmoid."""

    def __init__(
        self,
        n_features: int,
        hidden_size: int = 16,
        lr: float = 0.1,
        n_iter: int = 2000,
        random_state: int = 0,
    ):
        self.hidden_size = hidden_size
        self.lr = lr
        self.n_iter = n_iter
        rng = np.random.default_rng(random_state)
        # He initialization: scales weight variance for ReLU units.
        self.W1 = rng.normal(0, np.sqrt(2.0 / n_features), size=(n_features, hidden_size))
        self.b1 = np.zeros(hidden_size)
        self.W2 = rng.normal(0, np.sqrt(2.0 / hidden_size), size=(hidden_size, 1))
        self.b2 = np.zeros(1)
        self.loss_history_: list[float] = []

    def _forward(self, X: np.ndarray) -> dict:
        z1 = X @ self.W1 + self.b1
        a1 = _relu(z1)
        z2 = a1 @ self.W2 + self.b2
        a2 = _sigmoid(z2)
        return {"z1": z1, "a1": a1, "z2": z2, "a2": a2}

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        return self._forward(X)["a2"].ravel()

    def predict(self, X: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        return (self.predict_proba(X) >= threshold).astype(float)

    def _backward(self, X: np.ndarray, y: np.ndarray, cache: dict) -> dict:
        n = X.shape[0]
        y = y.reshape(-1, 1)
        a2 = cache["a2"]
        # d(BCE)/d(z2) simplifies to (a2 - y) when a2 = sigmoid(z2): the
        # sigmoid-derivative terms cancel with the BCE-derivative terms.
        dz2 = (a2 - y) / n
        dW2 = cache["a1"].T @ dz2
        db2 = dz2.sum(axis=0)
        da1 = dz2 @ self.W2.T
        dz1 = da1 * (cache["z1"] > 0)  # ReLU derivative: 1 where z1 > 0, else 0
        dW1 = X.T @ dz1
        db1 = dz1.sum(axis=0)
        return {"dW1": dW1, "db1": db1, "dW2": dW2, "db2": db2}

    def fit(self, X: np.ndarray, y: np.ndarray) -> "NeuralNetworkScratch":
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        self.loss_history_ = []
        for _ in range(self.n_iter):
            cache = self._forward(X)
            loss = binary_cross_entropy(y, cache["a2"].ravel())
            self.loss_history_.append(loss)
            grads = self._backward(X, y, cache)
            self.W1 -= self.lr * grads["dW1"]
            self.b1 -= self.lr * grads["db1"]
            self.W2 -= self.lr * grads["dW2"]
            self.b2 -= self.lr * grads["db2"]
        return self

    def score(self, X: np.ndarray, y: np.ndarray) -> float:
        return float(np.mean(self.predict(X) == np.asarray(y, dtype=float)))

    def get_params_flat(self) -> np.ndarray:
        return np.concatenate([self.W1.ravel(), self.b1.ravel(), self.W2.ravel(), self.b2.ravel()])

    def set_params_flat(self, flat: np.ndarray) -> None:
        n_features, hidden_size = self.W1.shape
        i = 0
        self.W1 = flat[i : i + n_features * hidden_size].reshape(n_features, hidden_size)
        i += n_features * hidden_size
        self.b1 = flat[i : i + hidden_size]
        i += hidden_size
        self.W2 = flat[i : i + hidden_size].reshape(hidden_size, 1)
        i += hidden_size
        self.b2 = flat[i : i + 1]

    def analytic_gradient_flat(self, X: np.ndarray, y: np.ndarray) -> np.ndarray:
        cache = self._forward(X)
        grads = self._backward(X, y, cache)
        return np.concatenate(
            [grads["dW1"].ravel(), grads["db1"].ravel(), grads["dW2"].ravel(), grads["db2"].ravel()]
        )


def numerical_gradient_flat(model: NeuralNetworkScratch, X: np.ndarray, y: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    """Central-difference gradient of the loss w.r.t. every flattened parameter."""
    params = model.get_params_flat().copy()
    grad = np.zeros_like(params)
    for i in range(len(params)):
        plus = params.copy()
        plus[i] += eps
        model.set_params_flat(plus)
        loss_plus = binary_cross_entropy(y, model.predict_proba(X))

        minus = params.copy()
        minus[i] -= eps
        model.set_params_flat(minus)
        loss_minus = binary_cross_entropy(y, model.predict_proba(X))

        grad[i] = (loss_plus - loss_minus) / (2 * eps)
    model.set_params_flat(params)
    return grad
