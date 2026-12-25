import pandas as pd
import pytest

from customer_churn import data, models

TARGET = data.TARGET


def test_load_churn_dataset_shape_and_no_nulls():
    df = data.load_churn_dataset()
    assert len(df) == 7032  # 7043 source rows minus 11 blank-TotalCharges rows
    assert "customerID" not in df.columns
    assert df.isna().sum().sum() == 0


def test_load_churn_dataset_target_is_binary():
    df = data.load_churn_dataset()
    assert set(df[TARGET].unique()) == {0, 1}


def test_load_churn_dataset_total_charges_is_numeric():
    df = data.load_churn_dataset()
    assert pd.api.types.is_numeric_dtype(df["TotalCharges"])


def test_build_models_returns_baseline_and_two_pipelines():
    built = models.build_models()
    assert set(built.keys()) == {
        "baseline_most_frequent",
        "logistic_regression",
        "random_forest",
    }


def test_cross_validate_models_returns_all_models_with_valid_ranges():
    df = data.load_churn_dataset()
    result = models.cross_validate_models(df, TARGET, cv=5)
    assert set(result["model"]) == {
        "baseline_most_frequent",
        "logistic_regression",
        "random_forest",
    }
    assert result["cv_mean_accuracy"].between(0, 1).all()
    assert result["cv_mean_churn_recall"].between(0, 1).all()


def test_baseline_has_zero_churn_recall():
    df = data.load_churn_dataset()
    result = models.cross_validate_models(df, TARGET, cv=5)
    baseline_recall = result.loc[
        result["model"] == "baseline_most_frequent", "cv_mean_churn_recall"
    ].iloc[0]
    assert baseline_recall == 0.0


def test_baseline_accuracy_matches_majority_class_share():
    df = data.load_churn_dataset()
    result = models.cross_validate_models(df, TARGET, cv=5)
    baseline_acc = result.loc[
        result["model"] == "baseline_most_frequent", "cv_mean_accuracy"
    ].iloc[0]
    majority_share = df[TARGET].value_counts(normalize=True).max()
    assert baseline_acc == pytest.approx(majority_share, abs=0.02)


def test_real_models_beat_baseline_on_churn_recall():
    df = data.load_churn_dataset()
    result = models.cross_validate_models(df, TARGET, cv=5)
    baseline_recall = result.loc[
        result["model"] == "baseline_most_frequent", "cv_mean_churn_recall"
    ].iloc[0]
    for name in ["logistic_regression", "random_forest"]:
        recall = result.loc[result["model"] == name, "cv_mean_churn_recall"].iloc[0]
        assert recall > baseline_recall


def test_evaluate_holdout_accuracy_and_confusion_matrix_shape():
    df = data.load_churn_dataset()
    result = models.evaluate_holdout(df, TARGET, "logistic_regression")
    assert 0.0 <= result["accuracy"] <= 1.0
    assert 0.0 <= result["churn_recall"] <= 1.0
    assert result["confusion_matrix"].shape == (2, 2)
    assert result["confusion_matrix"].to_numpy().sum() == result["test_size"]


def test_cross_validate_models_is_deterministic_across_runs():
    df = data.load_churn_dataset()
    first = models.cross_validate_models(df, TARGET, cv=5)
    second = models.cross_validate_models(df, TARGET, cv=5)
    pd.testing.assert_frame_equal(first, second)


def test_feature_importance_sums_close_to_one_and_is_sorted():
    df = data.load_churn_dataset()
    importances = models.feature_importance(df, TARGET)
    assert importances["importance"].sum() == pytest.approx(1.0, abs=1e-6)
    assert list(importances["importance"]) == sorted(
        importances["importance"], reverse=True
    )


@pytest.mark.parametrize("model_name", ["logistic_regression", "random_forest"])
def test_evaluate_holdout_works_for_every_model(model_name):
    df = data.load_churn_dataset()
    result = models.evaluate_holdout(df, TARGET, model_name)
    assert 0.0 <= result["accuracy"] <= 1.0
    assert result["test_size"] == pytest.approx(len(df) * 0.3, abs=2)
