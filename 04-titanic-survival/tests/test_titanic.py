import pandas as pd
import pytest

from titanic_survival import data, models


def test_load_titanic_dataset_shape_and_target():
    df, target = data.load_titanic_dataset()
    assert len(df) == 891
    assert target == "Survived"
    assert set(df[target].unique()) == {0, 1}
    assert df.isna().sum().sum() == 0


def test_load_titanic_dataset_drops_free_text_columns():
    df, _ = data.load_titanic_dataset()
    for col in ["PassengerId", "Name", "Ticket", "Cabin"]:
        assert col not in df.columns


def test_load_titanic_dataset_derives_title_and_family_features():
    df, _ = data.load_titanic_dataset()
    assert set(df["Title"].unique()) <= {"Mr", "Mrs", "Miss", "Master", "Rare"}
    assert (df["FamilySize"] == df["SibSp"] + df["Parch"] + 1).all()
    assert set(df["IsAlone"].unique()) <= {0, 1}
    assert ((df["FamilySize"] == 1) == (df["IsAlone"] == 1)).all()


def test_build_models_returns_baseline_and_three_classifiers():
    built = models.build_models()
    assert set(built.keys()) == {
        "baseline_most_frequent",
        "logistic_regression",
        "decision_tree",
        "random_forest",
    }


def test_cross_validate_models_returns_sorted_scores():
    df, target = data.load_titanic_dataset()
    result = models.cross_validate_models(df, target, cv=5)
    assert set(result["model"]) == {
        "baseline_most_frequent",
        "logistic_regression",
        "decision_tree",
        "random_forest",
    }
    assert list(result["cv_mean_accuracy"]) == sorted(result["cv_mean_accuracy"], reverse=True)
    assert result["cv_mean_accuracy"].between(0, 1).all()


def test_baseline_matches_majority_class_share():
    df, target = data.load_titanic_dataset()
    result = models.cross_validate_models(df, target, cv=5)
    baseline_acc = result.loc[result["model"] == "baseline_most_frequent", "cv_mean_accuracy"].iloc[0]
    majority_share = df[target].value_counts(normalize=True).max()
    assert baseline_acc == pytest.approx(majority_share, abs=0.02)


def test_real_models_beat_the_baseline():
    df, target = data.load_titanic_dataset()
    result = models.cross_validate_models(df, target, cv=5)
    baseline_acc = result.loc[result["model"] == "baseline_most_frequent", "cv_mean_accuracy"].iloc[0]
    for name in ["logistic_regression", "decision_tree", "random_forest"]:
        acc = result.loc[result["model"] == name, "cv_mean_accuracy"].iloc[0]
        assert acc > baseline_acc


def test_evaluate_holdout_accuracy_and_confusion_matrix_shape():
    df, target = data.load_titanic_dataset()
    result = models.evaluate_holdout(df, target, "logistic_regression")
    assert 0.0 <= result["accuracy"] <= 1.0
    assert result["confusion_matrix"].shape == (2, 2)
    assert result["confusion_matrix"].to_numpy().sum() == result["test_size"]


def test_cross_validate_models_is_deterministic_across_runs():
    df, target = data.load_titanic_dataset()
    first = models.cross_validate_models(df, target, cv=5)
    second = models.cross_validate_models(df, target, cv=5)
    pd.testing.assert_frame_equal(first, second)


def test_feature_importance_sums_to_one_and_is_sorted():
    df, target = data.load_titanic_dataset()
    importances = models.feature_importance(df, target)
    assert importances["importance"].sum() == pytest.approx(1.0, abs=1e-6)
    assert list(importances["importance"]) == sorted(importances["importance"], reverse=True)


@pytest.mark.parametrize("model_name", ["logistic_regression", "decision_tree", "random_forest"])
def test_evaluate_holdout_works_for_every_model(model_name):
    df, target = data.load_titanic_dataset()
    result = models.evaluate_holdout(df, target, model_name)
    assert result["model"] == model_name
    assert 0.0 <= result["accuracy"] <= 1.0
