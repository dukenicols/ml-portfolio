import numpy as np
import pytest
from sklearn.datasets import load_diabetes
from sklearn.linear_model import LinearRegression as SklearnLinearRegression
from sklearn.model_selection import train_test_split

from linreg.model import LinearRegressionScratch, mean_squared_error


@pytest.fixture
def synthetic():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, 3))
    true_w = np.array([2.0, -1.5, 0.5])
    true_b = 4.0
    y = X @ true_w + true_b + rng.normal(scale=0.01, size=200)
    return X, y, true_w, true_b


@pytest.fixture
def diabetes_split():
    data = load_diabetes()
    return train_test_split(data.data, data.target, test_size=0.2, random_state=0)


def test_normal_equation_recovers_known_coefficients(synthetic):
    X, y, true_w, true_b = synthetic
    model = LinearRegressionScratch(method="normal_equation").fit(X, y)
    assert model.coef_ == pytest.approx(true_w, abs=0.05)
    assert model.intercept_ == pytest.approx(true_b, abs=0.05)


def test_gradient_descent_recovers_known_coefficients(synthetic):
    X, y, true_w, true_b = synthetic
    model = LinearRegressionScratch(method="gradient_descent", lr=0.3, n_iter=1000).fit(X, y)
    assert model.coef_ == pytest.approx(true_w, abs=0.05)
    assert model.intercept_ == pytest.approx(true_b, abs=0.05)


def test_gradient_descent_loss_decreases_monotonically_after_warmup(synthetic):
    X, y, *_ = synthetic
    model = LinearRegressionScratch(method="gradient_descent", lr=0.3, n_iter=500).fit(X, y)
    tail = model.loss_history_[50:]
    assert all(tail[i + 1] <= tail[i] + 1e-9 for i in range(len(tail) - 1))


def test_predict_shape_matches_input_rows(synthetic):
    X, y, *_ = synthetic
    model = LinearRegressionScratch(method="normal_equation").fit(X, y)
    preds = model.predict(X[:10])
    assert preds.shape == (10,)


def test_predict_before_fit_raises():
    model = LinearRegressionScratch()
    with pytest.raises(RuntimeError):
        model.predict(np.zeros((3, 2)))


def test_invalid_method_raises():
    with pytest.raises(ValueError):
        LinearRegressionScratch(method="not_a_method")


def test_r2_is_one_for_perfect_fit(synthetic):
    X, y, true_w, true_b = synthetic
    model = LinearRegressionScratch(method="normal_equation").fit(X, y)
    assert model.score(X, y) > 0.999


def test_mean_squared_error_matches_definition():
    y_true = np.array([1.0, 2.0, 3.0])
    y_pred = np.array([1.0, 2.0, 5.0])
    assert mean_squared_error(y_true, y_pred) == pytest.approx(4.0 / 3.0)


def test_normal_equation_matches_sklearn_on_diabetes(diabetes_split):
    X_train, X_test, y_train, y_test = diabetes_split
    mean, std = X_train.mean(axis=0), X_train.std(axis=0)
    X_train_std = (X_train - mean) / std
    X_test_std = (X_test - mean) / std

    scratch = LinearRegressionScratch(method="normal_equation").fit(X_train_std, y_train)
    sk = SklearnLinearRegression().fit(X_train_std, y_train)

    assert scratch.coef_ == pytest.approx(sk.coef_, abs=1e-6)
    assert scratch.intercept_ == pytest.approx(sk.intercept_, abs=1e-6)
    assert scratch.score(X_test_std, y_test) == pytest.approx(sk.score(X_test_std, y_test), abs=1e-6)


def test_gradient_descent_approaches_normal_equation_on_diabetes(diabetes_split):
    X_train, X_test, y_train, y_test = diabetes_split
    mean, std = X_train.mean(axis=0), X_train.std(axis=0)
    X_train_std = (X_train - mean) / std
    X_test_std = (X_test - mean) / std

    normal_eq = LinearRegressionScratch(method="normal_equation").fit(X_train_std, y_train)
    grad_desc = LinearRegressionScratch(method="gradient_descent", lr=0.1, n_iter=5000).fit(X_train_std, y_train)

    assert grad_desc.coef_ == pytest.approx(normal_eq.coef_, abs=0.5)
    assert grad_desc.score(X_test_std, y_test) > 0.3
