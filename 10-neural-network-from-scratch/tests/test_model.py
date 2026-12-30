import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression

from nn.data import xor_dataset
from nn.model import NeuralNetworkScratch, binary_cross_entropy, numerical_gradient_flat


def test_forward_shape_and_range():
    model = NeuralNetworkScratch(n_features=3, hidden_size=5, random_state=0)
    X = np.random.default_rng(0).normal(size=(10, 3))
    proba = model.predict_proba(X)
    assert proba.shape == (10,)
    assert np.all((proba >= 0) & (proba <= 1))


def test_predict_is_thresholded_proba():
    model = NeuralNetworkScratch(n_features=3, hidden_size=5, random_state=0)
    X = np.random.default_rng(0).normal(size=(10, 3))
    proba = model.predict_proba(X)
    preds = model.predict(X)
    assert np.array_equal(preds, (proba >= 0.5).astype(float))


def test_gradient_matches_numerical_gradient():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(8, 5))
    y = rng.integers(0, 2, size=8).astype(float)
    model = NeuralNetworkScratch(n_features=5, hidden_size=4, random_state=2)

    analytic = model.analytic_gradient_flat(X, y)
    numeric = numerical_gradient_flat(model, X, y)

    rel_error = np.linalg.norm(analytic - numeric) / (
        np.linalg.norm(analytic) + np.linalg.norm(numeric) + 1e-12
    )
    assert rel_error < 1e-5


def test_training_reduces_loss():
    rng = np.random.default_rng(3)
    X = rng.normal(size=(50, 4))
    y = (X[:, 0] + X[:, 1] > 0).astype(float)
    model = NeuralNetworkScratch(n_features=4, hidden_size=6, lr=0.3, n_iter=200, random_state=0)
    model.fit(X, y)
    assert model.loss_history_[-1] < model.loss_history_[0]
    assert model.loss_history_[-1] < binary_cross_entropy(y, np.full_like(y, 0.5))


def test_learns_xor_unlike_a_linear_model():
    X, y = xor_dataset()
    base_X = np.array([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])
    base_y = np.array([0.0, 1.0, 1.0, 0.0])

    model = NeuralNetworkScratch(n_features=2, hidden_size=4, lr=0.5, n_iter=3000, random_state=0)
    model.fit(X, y)
    assert np.array_equal(model.predict(base_X), base_y)

    linear = LogisticRegression()
    linear.fit(X, y)
    # A linear decision boundary cannot separate XOR: it should not solve all 4 points.
    assert linear.score(base_X, base_y) < 1.0


def test_fit_is_deterministic_given_seed():
    rng = np.random.default_rng(4)
    X = rng.normal(size=(20, 3))
    y = rng.integers(0, 2, size=20).astype(float)

    model_a = NeuralNetworkScratch(n_features=3, hidden_size=5, n_iter=50, random_state=42)
    model_a.fit(X, y)
    model_b = NeuralNetworkScratch(n_features=3, hidden_size=5, n_iter=50, random_state=42)
    model_b.fit(X, y)

    np.testing.assert_allclose(model_a.get_params_flat(), model_b.get_params_flat())


def test_score_matches_manual_accuracy():
    rng = np.random.default_rng(5)
    X = rng.normal(size=(30, 3))
    y = rng.integers(0, 2, size=30).astype(float)
    model = NeuralNetworkScratch(n_features=3, hidden_size=4, n_iter=10, random_state=0)
    model.fit(X, y)
    manual_acc = float(np.mean(model.predict(X) == y))
    assert model.score(X, y) == pytest.approx(manual_acc)


def test_set_params_flat_round_trips():
    model = NeuralNetworkScratch(n_features=5, hidden_size=4, random_state=0)
    flat = model.get_params_flat().copy()
    model.W1 += 1.0  # mutate, then restore via set_params_flat
    model.set_params_flat(flat)
    np.testing.assert_allclose(model.get_params_flat(), flat)


def test_binary_cross_entropy_is_zero_for_perfect_predictions():
    y = np.array([0.0, 1.0, 1.0, 0.0])
    y_pred = np.array([1e-12, 1 - 1e-12, 1 - 1e-12, 1e-12])
    assert binary_cross_entropy(y, y_pred) < 1e-6


def test_more_hidden_units_does_not_error_on_single_sample():
    model = NeuralNetworkScratch(n_features=3, hidden_size=10, n_iter=5, random_state=0)
    X = np.array([[0.1, 0.2, 0.3]])
    y = np.array([1.0])
    model.fit(X, y)
    assert model.predict_proba(X).shape == (1,)
