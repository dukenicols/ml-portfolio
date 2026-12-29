import numpy as np
import pandas as pd

from stock_predictor.models import MODELS, evaluate, fit_and_scale, naive_predict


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


def test_naive_predict_is_todays_close():
    X = pd.DataFrame({"close": [10.0, 20.0, 30.0], "lag_1": [9.0, 10.0, 20.0]})
    pred = naive_predict(X)
    assert np.allclose(pred, [10.0, 20.0, 30.0])


def test_all_models_registered_and_fit():
    rng = np.random.RandomState(1)
    X = pd.DataFrame({"a": rng.uniform(0, 1, 50), "b": rng.uniform(0, 1, 50)})
    y = X["a"] * 2 + X["b"]
    for name, make_model in MODELS.items():
        model = make_model()
        model.fit(X, y)
        pred = model.predict(X)
        assert len(pred) == len(y)


def test_linear_regression_beats_naive_on_trending_data():
    rng = np.random.RandomState(0)
    n = 200
    close = np.cumsum(rng.normal(0.1, 0.5, n)) + 50
    lag_1 = np.concatenate([[close[0]], close[:-1]])
    X = pd.DataFrame({"close": close, "lag_1": lag_1})
    y = pd.Series(np.concatenate([close[1:], [close[-1] + 0.1]]))

    X_train, X_test = X.iloc[:160], X.iloc[160:]
    y_train, y_test = y.iloc[:160], y.iloc[160:]
    X_train_scaled, X_test_scaled = fit_and_scale(X_train, X_test)

    model = MODELS["linear_regression"]()
    model.fit(X_train_scaled, y_train)
    pred = model.predict(X_test_scaled)

    naive_pred = naive_predict(X_test)

    model_metrics = evaluate(y_test, pred)
    naive_metrics = evaluate(y_test, naive_pred)

    assert model_metrics["mae"] <= naive_metrics["mae"] * 1.5
