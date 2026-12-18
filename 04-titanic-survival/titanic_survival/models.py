"""Compare a majority-class baseline against a few standard classifiers on
Titanic survival, with cross-validation to pick a model and a held-out test
set to report an honest accuracy.
"""

from __future__ import annotations

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

RANDOM_STATE = 0

NUMERIC_FEATURES = ["Age", "Fare", "SibSp", "Parch", "FamilySize", "IsAlone"]
CATEGORICAL_FEATURES = ["Pclass", "Sex", "Embarked", "Title"]


def _preprocessor() -> ColumnTransformer:
    """Scale numeric columns, one-hot encode categoricals (`Pclass` is encoded
    as a category, not treated as an ordered number, since 1st/2nd/3rd class
    differ in more than just ranking — fare, deck access, lifeboat priority).
    """
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_FEATURES),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
        ]
    )


def build_models() -> dict:
    """A majority-class baseline plus three standard classifiers, each a
    Pipeline so cross-validation refits the preprocessor on every fold.
    """
    return {
        "baseline_most_frequent": DummyClassifier(strategy="most_frequent"),
        "logistic_regression": Pipeline(
            [
                ("prep", _preprocessor()),
                ("clf", LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)),
            ]
        ),
        "decision_tree": Pipeline(
            [
                ("prep", _preprocessor()),
                ("clf", DecisionTreeClassifier(max_depth=4, random_state=RANDOM_STATE)),
            ]
        ),
        "random_forest": Pipeline(
            [
                ("prep", _preprocessor()),
                (
                    "clf",
                    RandomForestClassifier(
                        n_estimators=200, max_depth=6, random_state=RANDOM_STATE
                    ),
                ),
            ]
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

    labels = [0, 1]
    return {
        "model": model_name,
        "test_size": len(y_test),
        "accuracy": round(accuracy_score(y_test, y_pred), 4),
        "confusion_matrix": pd.DataFrame(
            confusion_matrix(y_test, y_pred, labels=labels),
            index=["true_died", "true_survived"],
            columns=["pred_died", "pred_survived"],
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
