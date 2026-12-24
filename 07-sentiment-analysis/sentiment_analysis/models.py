"""Baseline vs. two TF-IDF + classic-ML pipelines for movie-review sentiment."""

from __future__ import annotations

import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

RANDOM_STATE = 42


def build_models() -> dict:
    """Baseline plus two TF-IDF pipelines, each a fresh unfit estimator."""
    tfidf_kwargs = dict(stop_words="english", ngram_range=(1, 2), max_features=10_000)
    return {
        "baseline_most_frequent": DummyClassifier(strategy="most_frequent"),
        "tfidf_logistic_regression": Pipeline(
            [
                ("tfidf", TfidfVectorizer(**tfidf_kwargs)),
                ("clf", LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)),
            ]
        ),
        "tfidf_naive_bayes": Pipeline(
            [
                ("tfidf", TfidfVectorizer(**tfidf_kwargs)),
                ("clf", MultinomialNB()),
            ]
        ),
    }


def cross_validate_models(texts: pd.Series, labels: pd.Series, cv: int = 5) -> pd.DataFrame:
    """5-fold stratified CV accuracy for every model, best first."""
    skf = StratifiedKFold(n_splits=cv, shuffle=True, random_state=RANDOM_STATE)
    rows = []
    for name, model in build_models().items():
        scores = cross_val_score(model, texts, labels, cv=skf, scoring="accuracy")
        rows.append({"model": name, "mean_accuracy": scores.mean(), "std_accuracy": scores.std()})
    return pd.DataFrame(rows).sort_values("mean_accuracy", ascending=False).reset_index(drop=True)


def evaluate_holdout(texts: pd.Series, labels: pd.Series, model_name: str, test_size: float = 0.2) -> dict:
    """Fit model_name on a train split, evaluate once on a held-out test split."""
    x_train, x_test, y_train, y_test = train_test_split(
        texts, labels, test_size=test_size, stratify=labels, random_state=RANDOM_STATE
    )
    model = build_models()[model_name]
    model.fit(x_train, y_train)
    preds = model.predict(x_test)
    accuracy = (preds == y_test).mean()
    cm = pd.DataFrame(
        confusion_matrix(y_test, preds),
        index=["true_neg", "true_pos"],
        columns=["pred_neg", "pred_pos"],
    )
    return {"accuracy": accuracy, "confusion_matrix": cm, "test_size": len(y_test), "model": model}


def top_predictive_words(texts: pd.Series, labels: pd.Series, n: int = 10) -> pd.DataFrame:
    """Refit the logistic-regression pipeline on all data, rank words by coefficient."""
    model = build_models()["tfidf_logistic_regression"]
    model.fit(texts, labels)
    vocab = model.named_steps["tfidf"].get_feature_names_out()
    coefs = model.named_steps["clf"].coef_[0]
    df = pd.DataFrame({"word": vocab, "coefficient": coefs}).sort_values("coefficient")
    top_negative = df.head(n).assign(direction="negative")
    top_positive = df.tail(n).sort_values("coefficient", ascending=False).assign(direction="positive")
    return pd.concat([top_positive, top_negative], ignore_index=True)
