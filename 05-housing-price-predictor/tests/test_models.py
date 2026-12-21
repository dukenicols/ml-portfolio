import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from housing_predictor.models import MODELS, baseline_predict, evaluate, fit_and_scale


def test_evaluate_known_values():
    y_true = np.array([100.0, 200.0, 300.0])
    y_pred = np.array([100.0, 200.0, 300.0])
    metrics = evaluate(y_true, y_pred)
    assert metrics["mae"] == 0.0
    assert metrics["rmse"] == 0.0
    assert metrics["r2"] == 1.0


def test_evaluate_mae_rmse_on_fixed_error():
    y_true = np.array([0.0, 0.0, 0.0, 0.0])
    y_pred = np.array([10.0, -10.0, 10.0, -10.0])
    metrics = evaluate(y_true, y_pred)
    assert metrics["mae"] == 10.0
    assert metrics["rmse"] == 10.0


def test_baseline_predicts_training_mean():
    y_train = pd.Series([10.0, 20.0, 30.0])
    preds = baseline_predict(y_train, n_test=5)
    assert len(preds) == 5
    assert np.allclose(preds, 20.0)


def test_linear_regression_beats_baseline_on_linear_data():
    rng = np.random.RandomState(0)
    X = pd.DataFrame({"x": rng.uniform(0, 10, 200)})
    y = 3 * X["x"] + 5 + rng.normal(0, 0.1, 200)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)
    X_train_scaled, X_test_scaled = fit_and_scale(X_train, X_test)

    model = MODELS["linear_regression"]()
    model.fit(X_train_scaled, y_train)
    pred = model.predict(X_test_scaled)

    baseline_pred = baseline_predict(y_train, len(y_test))

    model_metrics = evaluate(y_test, pred)
    baseline_metrics = evaluate(y_test, baseline_pred)

    assert model_metrics["mae"] < baseline_metrics["mae"]
    assert model_metrics["r2"] > 0.99


def test_all_models_registered_and_fit():
    rng = np.random.RandomState(1)
    X = pd.DataFrame({"a": rng.uniform(0, 1, 50), "b": rng.uniform(0, 1, 50)})
    y = X["a"] * 2 + X["b"]
    for name, make_model in MODELS.items():
        model = make_model()
        model.fit(X, y)
        pred = model.predict(X)
        assert len(pred) == len(y)
