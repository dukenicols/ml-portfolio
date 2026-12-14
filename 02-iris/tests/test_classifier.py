import pandas as pd
import pytest

from iris_classifier import data, models


def test_load_iris_dataset_shape_and_target():
    df, target = data.load_iris_dataset()
    assert df.shape == (150, 5)
    assert target == "species"
    assert set(df[target].unique()) == {"setosa", "versicolor", "virginica"}
    assert df[target].value_counts().to_dict() == {"setosa": 50, "versicolor": 50, "virginica": 50}


def test_build_models_returns_three_classifiers():
    built = models.build_models()
    assert set(built.keys()) == {"logistic_regression", "knn_k5", "decision_tree"}


def test_cross_validate_models_returns_sorted_scores():
    df, target = data.load_iris_dataset()
    result = models.cross_validate_models(df, target, cv=5)
    assert set(result["model"]) == {"logistic_regression", "knn_k5", "decision_tree"}
    assert list(result["cv_mean_accuracy"]) == sorted(result["cv_mean_accuracy"], reverse=True)
    assert result["cv_mean_accuracy"].between(0, 1).all()


def test_evaluate_holdout_accuracy_and_confusion_matrix_shape():
    df, target = data.load_iris_dataset()
    result = models.evaluate_holdout(df, target, "logistic_regression")
    assert 0.0 <= result["accuracy"] <= 1.0
    assert result["confusion_matrix"].shape == (3, 3)
    # rows (true labels) sum to the per-class holdout count
    assert result["confusion_matrix"].to_numpy().sum() == result["test_size"]


def test_evaluate_holdout_is_separable_enough_to_beat_random_guessing():
    # Iris is a famously easy dataset; a sane classifier should clear a low bar.
    df, target = data.load_iris_dataset()
    result = models.evaluate_holdout(df, target, "decision_tree")
    assert result["accuracy"] > 0.5  # random guessing on 3 balanced classes is ~0.33


def test_cross_validate_models_is_deterministic_across_runs():
    df, target = data.load_iris_dataset()
    first = models.cross_validate_models(df, target, cv=5)
    second = models.cross_validate_models(df, target, cv=5)
    pd.testing.assert_frame_equal(first, second)


@pytest.mark.parametrize("model_name", ["logistic_regression", "knn_k5", "decision_tree"])
def test_evaluate_holdout_works_for_every_model(model_name):
    df, target = data.load_iris_dataset()
    result = models.evaluate_holdout(df, target, model_name)
    assert result["model"] == model_name
    assert 0.0 <= result["accuracy"] <= 1.0
