import pandas as pd
import pytest

from image_classifier import data, models


def test_load_digits_dataset_shape_and_target():
    df, target = data.load_digits_dataset()
    assert df.shape == (1797, 65)
    assert target == "digit"
    assert set(df[target].unique()) == {str(d) for d in range(10)}


def test_load_digit_images_shape():
    images = data.load_digit_images()
    assert images.shape == (1797, 8, 8)


def test_build_models_returns_four_classifiers():
    built = models.build_models()
    assert set(built.keys()) == {"logistic_regression", "svm_rbf", "random_forest", "mlp_64_32"}


def test_cross_validate_models_returns_sorted_scores():
    df, target = data.load_digits_dataset()
    result = models.cross_validate_models(df, target, cv=5)
    assert set(result["model"]) == {"logistic_regression", "svm_rbf", "random_forest", "mlp_64_32"}
    assert list(result["cv_mean_accuracy"]) == sorted(result["cv_mean_accuracy"], reverse=True)
    assert result["cv_mean_accuracy"].between(0, 1).all()


def test_evaluate_holdout_accuracy_and_confusion_matrix_shape():
    df, target = data.load_digits_dataset()
    result = models.evaluate_holdout(df, target, "logistic_regression")
    assert 0.0 <= result["accuracy"] <= 1.0
    assert result["confusion_matrix"].shape == (10, 10)
    assert result["confusion_matrix"].to_numpy().sum() == result["test_size"]


def test_evaluate_holdout_beats_random_guessing():
    # 10 balanced-ish classes: random guessing is ~0.10 accuracy.
    df, target = data.load_digits_dataset()
    result = models.evaluate_holdout(df, target, "random_forest")
    assert result["accuracy"] > 0.5


def test_cross_validate_models_is_deterministic_across_runs():
    df, target = data.load_digits_dataset()
    first = models.cross_validate_models(df, target, cv=5)
    second = models.cross_validate_models(df, target, cv=5)
    pd.testing.assert_frame_equal(first, second)


@pytest.mark.parametrize(
    "model_name", ["logistic_regression", "svm_rbf", "random_forest", "mlp_64_32"]
)
def test_evaluate_holdout_works_for_every_model(model_name):
    df, target = data.load_digits_dataset()
    result = models.evaluate_holdout(df, target, model_name)
    assert result["model"] == model_name
    assert 0.0 <= result["accuracy"] <= 1.0
