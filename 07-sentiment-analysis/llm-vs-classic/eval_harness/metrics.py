"""Metrics for grading a classifier's predictions, written so they work
whether the predictions came from scikit-learn or from a prompted LLM.

Accuracy/precision/recall/F1 answer "is the label right". They're not enough
once a model can also be miscalibrated (confident and wrong), inconsistent
with itself, or fail to return a usable label at all -- none of which a
scikit-learn classifier can do, and all of which a prompted LLM can.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix as sk_confusion_matrix
from sklearn.metrics import precision_recall_fscore_support


def classification_metrics(y_true, y_pred) -> dict:
    """Accuracy, precision, recall, F1 for a binary 0/1 label."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="binary", zero_division=0
    )
    return {
        "accuracy": float((y_true == y_pred).mean()),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
    }


def confusion(y_true, y_pred) -> pd.DataFrame:
    cm = sk_confusion_matrix(y_true, y_pred)
    return pd.DataFrame(cm, index=["true_neg", "true_pos"], columns=["pred_neg", "pred_pos"])


def cohens_kappa(y1, y2) -> float:
    """Agreement between two raters on the same items, corrected for the
    agreement you'd expect by chance given each rater's label distribution.

    Two raters who both predict the majority class 95% of the time will agree
    often by chance alone; kappa is 0 for exactly that much agreement and 1
    for perfect agreement. Useful for comparing two independently-run judges
    (two LLM calls, or an LLM judge vs. a human) where plain "percent
    agreement" overstates how much the raters actually agree.
    """
    y1 = np.asarray(y1)
    y2 = np.asarray(y2)
    n = len(y1)
    observed = float((y1 == y2).mean())
    p1 = np.array([(y1 == 0).mean(), (y1 == 1).mean()])
    p2 = np.array([(y2 == 0).mean(), (y2 == 1).mean()])
    expected = float((p1 * p2).sum())
    if expected == 1.0:
        return 1.0
    return (observed - expected) / (1 - expected)


def brier_score(y_true, p_pred) -> float:
    """Mean squared error between the predicted probability of class 1 and
    the true 0/1 label. 0 is perfect, 0.25 is what "always predict 0.5"
    scores on a balanced dataset. Classic ML models give you this for free
    via predict_proba; an LLM only gives it to you if you ask it to report a
    confidence, and that confidence may not be trustworthy -- this is the
    metric that tells you whether it is.
    """
    y_true = np.asarray(y_true, dtype=float)
    p_pred = np.asarray(p_pred, dtype=float)
    return float(np.mean((p_pred - y_true) ** 2))


def expected_calibration_error(y_true, p_pred, n_bins: int = 10) -> float:
    """Average gap between predicted confidence and actual accuracy, within
    equal-width confidence bins. 0 means "90%-confident predictions are
    right 90% of the time, 60%-confident predictions are right 60% of the
    time", i.e. the model's stated confidence can be taken at face value.
    """
    y_true = np.asarray(y_true, dtype=float)
    p_pred = np.asarray(p_pred, dtype=float)
    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    n = len(y_true)
    ece = 0.0
    for lo, hi in zip(bin_edges[:-1], bin_edges[1:]):
        in_bin = (p_pred > lo) & (p_pred <= hi) if lo > 0 else (p_pred >= lo) & (p_pred <= hi)
        if not in_bin.any():
            continue
        bin_confidence = p_pred[in_bin].mean()
        bin_accuracy = y_true[in_bin].mean()
        ece += (in_bin.sum() / n) * abs(bin_confidence - bin_accuracy)
    return float(ece)
