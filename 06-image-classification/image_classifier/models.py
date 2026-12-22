"""Compare a few standard image classifiers on digits with cross-validation,
then evaluate the winner on a held-out test set.
"""

from __future__ import annotations

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

RANDOM_STATE = 0


def build_models() -> dict:
    """Four classifiers spanning linear, kernel, tree-ensemble and a small
    neural net. Logistic regression and the SVM get a StandardScaler since
    they're gradient/distance based; the forest doesn't need one; the MLP
    scales its own inputs internally but a scaler still speeds convergence.
    """
    return {
        "logistic_regression": make_pipeline(
            StandardScaler(), LogisticRegression(max_iter=2000, random_state=RANDOM_STATE)
        ),
        "svm_rbf": make_pipeline(
            StandardScaler(), SVC(kernel="rbf", gamma="scale", random_state=RANDOM_STATE)
        ),
        "random_forest": RandomForestClassifier(n_estimators=200, random_state=RANDOM_STATE),
        "mlp_64_32": make_pipeline(
            StandardScaler(),
            MLPClassifier(
                hidden_layer_sizes=(64, 32),
                max_iter=500,
                random_state=RANDOM_STATE,
            ),
        ),
    }


def cross_validate_models(df: pd.DataFrame, target: str, cv: int = 5) -> pd.DataFrame:
    """Stratified k-fold accuracy for each model, mean and std across folds."""
    X, y = df.drop(columns=[target]), df[target]
    splitter = StratifiedKFold(n_splits=cv, shuffle=True, random_state=RANDOM_STATE)
    rows = []
    for name, model in build_models().items():
        scores = cross_val_score(model, X, y, cv=splitter, scoring="accuracy")
        rows.append(
            {
                "model": name,
                "cv_mean_accuracy": round(scores.mean(), 4),
                "cv_std_accuracy": round(scores.std(), 4),
            }
        )
    return pd.DataFrame(rows).sort_values("cv_mean_accuracy", ascending=False).reset_index(drop=True)


def evaluate_holdout(
    df: pd.DataFrame, target: str, model_name: str, test_size: float = 0.3
) -> dict:
    """Fit `model_name` on a train split, evaluate on a held-out test split."""
    X, y = df.drop(columns=[target]), df[target]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=RANDOM_STATE
    )
    model = build_models()[model_name]
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    labels = sorted(y.unique())
    return {
        "model": model_name,
        "test_size": len(y_test),
        "accuracy": round(accuracy_score(y_test, y_pred), 4),
        "confusion_matrix": pd.DataFrame(
            confusion_matrix(y_test, y_pred, labels=labels),
            index=[f"true_{l}" for l in labels],
            columns=[f"pred_{l}" for l in labels],
        ),
        "classification_report": classification_report(y_test, y_pred, labels=labels, output_dict=True),
    }
