"""Compare a few simple classifiers on Iris with cross-validation, then
evaluate the winner on a held-out test set.
"""

from __future__ import annotations

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

RANDOM_STATE = 0


def build_models() -> dict:
    """Three simple, standard classifiers. KNN and logistic regression get a
    StandardScaler since they're distance/gradient based; the tree doesn't need one.
    """
    return {
        "logistic_regression": make_pipeline(
            StandardScaler(), LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)
        ),
        "knn_k5": make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5)),
        "decision_tree": DecisionTreeClassifier(max_depth=3, random_state=RANDOM_STATE),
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
