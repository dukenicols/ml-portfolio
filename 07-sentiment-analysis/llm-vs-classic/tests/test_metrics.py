import numpy as np
import pytest

from eval_harness import metrics


def test_classification_metrics_perfect_predictions():
    y_true = [0, 1, 0, 1, 1, 0]
    result = metrics.classification_metrics(y_true, y_true)
    assert result["accuracy"] == 1.0
    assert result["precision"] == 1.0
    assert result["recall"] == 1.0
    assert result["f1"] == 1.0


def test_classification_metrics_all_wrong():
    y_true = [0, 1, 0, 1]
    y_pred = [1, 0, 1, 0]
    result = metrics.classification_metrics(y_true, y_pred)
    assert result["accuracy"] == 0.0
    assert result["f1"] == 0.0


def test_confusion_shape_and_total():
    y_true = [0, 0, 1, 1, 1]
    y_pred = [0, 1, 1, 1, 0]
    cm = metrics.confusion(y_true, y_pred)
    assert cm.shape == (2, 2)
    assert cm.to_numpy().sum() == len(y_true)


def test_cohens_kappa_perfect_agreement():
    y1 = [0, 1, 0, 1, 1, 0, 0, 1]
    assert metrics.cohens_kappa(y1, y1) == pytest.approx(1.0)


def test_cohens_kappa_chance_agreement_is_near_zero():
    rng = np.random.default_rng(42)
    y1 = rng.integers(0, 2, size=5000)
    y2 = rng.integers(0, 2, size=5000)
    kappa = metrics.cohens_kappa(y1, y2)
    assert abs(kappa) < 0.05


def test_cohens_kappa_textbook_example():
    # Two raters, 100 items. Rater 1 says yes on the first 70, rater 2 says
    # yes on 40 of those plus 20 of the 30 rater 1 said no to: 50 agreements
    # (40 yes/yes + 10 no/no), 50 disagreements -- observed agreement = 0.5.
    y1 = np.array([1] * 70 + [0] * 30)
    y2 = np.array([1] * 40 + [0] * 30 + [0] * 10 + [1] * 20)
    kappa = metrics.cohens_kappa(y1, y2)
    observed = (y1 == y2).mean()
    assert observed == pytest.approx(0.5)
    assert kappa < observed  # kappa discounts for chance agreement


def test_brier_score_perfect_predictions_is_zero():
    y_true = [0, 1, 1, 0]
    p_pred = [0.0, 1.0, 1.0, 0.0]
    assert metrics.brier_score(y_true, p_pred) == pytest.approx(0.0)


def test_brier_score_always_half_on_balanced_labels():
    y_true = [0, 1, 0, 1]
    p_pred = [0.5, 0.5, 0.5, 0.5]
    assert metrics.brier_score(y_true, p_pred) == pytest.approx(0.25)


def test_brier_score_confidently_wrong_is_worst_case():
    y_true = [0, 1]
    p_pred = [1.0, 0.0]
    assert metrics.brier_score(y_true, p_pred) == pytest.approx(1.0)


def test_expected_calibration_error_perfectly_calibrated_is_zero():
    rng = np.random.default_rng(0)
    p_pred = np.repeat([0.1, 0.3, 0.5, 0.7, 0.9], 2000)
    y_true = rng.binomial(1, p_pred)
    ece = metrics.expected_calibration_error(y_true, p_pred, n_bins=10)
    assert ece < 0.03


def test_expected_calibration_error_overconfident_model_is_high():
    # Model says 99% confident but is only right half the time.
    y_true = np.array([0, 1] * 500)
    p_pred = np.full(1000, 0.99)
    ece = metrics.expected_calibration_error(y_true, p_pred, n_bins=10)
    assert ece > 0.4
