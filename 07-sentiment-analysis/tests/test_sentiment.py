import pandas as pd
import pytest

from sentiment_analysis import data, models


def test_load_sentiment_dataset_shape_and_labels():
    texts, labels = data.load_sentiment_dataset()
    assert len(texts) == 2000
    assert len(labels) == 2000
    assert set(labels.unique()) == {0, 1}
    assert labels.value_counts().to_dict() == {0: 1000, 1: 1000}


def test_load_sentiment_dataset_texts_are_nonempty_strings():
    texts, _ = data.load_sentiment_dataset()
    assert texts.map(lambda t: isinstance(t, str) and len(t) > 0).all()


def test_build_models_returns_baseline_and_two_pipelines():
    built = models.build_models()
    assert set(built.keys()) == {
        "baseline_most_frequent",
        "tfidf_logistic_regression",
        "tfidf_naive_bayes",
    }


def test_cross_validate_models_returns_sorted_scores():
    texts, labels = data.load_sentiment_dataset()
    result = models.cross_validate_models(texts, labels, cv=5)
    assert set(result["model"]) == {
        "baseline_most_frequent",
        "tfidf_logistic_regression",
        "tfidf_naive_bayes",
    }
    assert list(result["mean_accuracy"]) == sorted(result["mean_accuracy"], reverse=True)
    assert result["mean_accuracy"].between(0, 1).all()


def test_baseline_matches_majority_class_share():
    texts, labels = data.load_sentiment_dataset()
    result = models.cross_validate_models(texts, labels, cv=5)
    baseline_acc = result.loc[result["model"] == "baseline_most_frequent", "mean_accuracy"].iloc[0]
    majority_share = labels.value_counts(normalize=True).max()
    assert baseline_acc == pytest.approx(majority_share, abs=0.02)


def test_real_models_beat_the_baseline():
    texts, labels = data.load_sentiment_dataset()
    result = models.cross_validate_models(texts, labels, cv=5)
    baseline_acc = result.loc[result["model"] == "baseline_most_frequent", "mean_accuracy"].iloc[0]
    for name in ["tfidf_logistic_regression", "tfidf_naive_bayes"]:
        acc = result.loc[result["model"] == name, "mean_accuracy"].iloc[0]
        assert acc > baseline_acc


def test_evaluate_holdout_accuracy_and_confusion_matrix_shape():
    texts, labels = data.load_sentiment_dataset()
    result = models.evaluate_holdout(texts, labels, "tfidf_logistic_regression")
    assert 0.0 <= result["accuracy"] <= 1.0
    assert result["confusion_matrix"].shape == (2, 2)
    assert result["confusion_matrix"].to_numpy().sum() == result["test_size"]


def test_cross_validate_models_is_deterministic_across_runs():
    texts, labels = data.load_sentiment_dataset()
    first = models.cross_validate_models(texts, labels, cv=5)
    second = models.cross_validate_models(texts, labels, cv=5)
    pd.testing.assert_frame_equal(first, second)


def test_top_predictive_words_has_expected_shape_and_directions():
    texts, labels = data.load_sentiment_dataset()
    top_words = models.top_predictive_words(texts, labels, n=10)
    assert len(top_words) == 20
    assert set(top_words["direction"]) == {"positive", "negative"}
    positive = top_words[top_words["direction"] == "positive"]["coefficient"]
    negative = top_words[top_words["direction"] == "negative"]["coefficient"]
    assert (positive > 0).all()
    assert (negative < 0).all()


@pytest.mark.parametrize("model_name", ["tfidf_logistic_regression", "tfidf_naive_bayes"])
def test_evaluate_holdout_works_for_every_model(model_name):
    texts, labels = data.load_sentiment_dataset()
    result = models.evaluate_holdout(texts, labels, model_name)
    assert 0.0 <= result["accuracy"] <= 1.0
    assert result["test_size"] == 400
