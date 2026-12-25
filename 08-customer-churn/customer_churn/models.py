"""Majority-class baseline vs. logistic regression and random forest on
Telco customer churn, with the churn class's own recall surfaced alongside
accuracy — accuracy alone is misleading on a 73.5% / 26.5% class split.
"""

from __future__ import annotations

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, recall_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

RANDOM_STATE = 0

NUMERIC_FEATURES = ["SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges"]
CATEGORICAL_FEATURES = [
    "gender",
    "Partner",
    "Dependents",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
]


def _preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_FEATURES),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
        ]
    )


def build_models() -> dict:
    """Baseline plus two classifiers, each a fresh unfit Pipeline so
    cross-validation refits the preprocessor on every fold's training data.
    """
    return {
        "baseline_most_frequent": DummyClassifier(strategy="most_frequent"),
        "logistic_regression": Pipeline(
            [
                ("prep", _preprocessor()),
                (
                    "clf",
                    LogisticRegression(
                        max_iter=1000, class_weight="balanced", random_state=RANDOM_STATE
                    ),
                ),
            ]
        ),
        "random_forest": Pipeline(
            [
                ("prep", _preprocessor()),
                (
                    "clf",
                    RandomForestClassifier(
                        n_estimators=300,
                        max_depth=8,
                        class_weight="balanced",
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
    }


def cross_validate_models(df: pd.DataFrame, target: str, cv: int = 5) -> pd.DataFrame:
    """Stratified k-fold accuracy and churn-class recall for each model."""
    X, y = df.drop(columns=[target]), df[target]
    splitter = StratifiedKFold(n_splits=cv, shuffle=True, random_state=RANDOM_STATE)
    rows = []
    for name, model in build_models().items():
        acc_scores = cross_val_score(model, X, y, cv=splitter, scoring="accuracy")
        recall_scores = cross_val_score(model, X, y, cv=splitter, scoring="recall")
        rows.append(
            {
                "model": name,
                "cv_mean_accuracy": round(acc_scores.mean(), 4),
                "cv_std_accuracy": round(acc_scores.std(), 4),
                "cv_mean_churn_recall": round(recall_scores.mean(), 4),
            }
        )
    return (
        pd.DataFrame(rows)
        .sort_values("cv_mean_churn_recall", ascending=False)
        .reset_index(drop=True)
    )


def evaluate_holdout(
    df: pd.DataFrame, target: str, model_name: str, test_size: float = 0.3
) -> dict:
    """Fit `model_name` on a train split, evaluate once on a held-out test split."""
    X, y = df.drop(columns=[target]), df[target]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=RANDOM_STATE
    )
    model = build_models()[model_name]
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    labels = [0, 1]
    return {
        "model": model_name,
        "test_size": len(y_test),
        "accuracy": round(accuracy_score(y_test, y_pred), 4),
        "churn_recall": round(recall_score(y_test, y_pred), 4),
        "confusion_matrix": pd.DataFrame(
            confusion_matrix(y_test, y_pred, labels=labels),
            index=["true_stayed", "true_churned"],
            columns=["pred_stayed", "pred_churned"],
        ),
    }


def feature_importance(df: pd.DataFrame, target: str) -> pd.DataFrame:
    """Random forest feature importances, mapped back to readable names."""
    X, y = df.drop(columns=[target]), df[target]
    model = build_models()["random_forest"]
    model.fit(X, y)

    names = model.named_steps["prep"].get_feature_names_out()
    importances = model.named_steps["clf"].feature_importances_
    return (
        pd.DataFrame({"feature": names, "importance": importances})
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )
