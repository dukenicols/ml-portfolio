"""Load the movie-review polarity dataset used by this project.

The CSV is the 2000-review Cornell "Sentiment Polarity Dataset v2.0"
(Pang & Lee, 2004), downloaded once from the NLTK data mirror and
committed to ``data/movie_reviews.csv`` so the project doesn't depend
on a live download at run time. See the README for the license note.
"""

from __future__ import annotations

import os

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(os.path.dirname(HERE), "data", "movie_reviews.csv")


def load_sentiment_dataset(path: str = DATA_PATH) -> tuple[pd.Series, pd.Series]:
    """Return (texts, labels) with labels mapped to 0 (neg) / 1 (pos)."""
    df = pd.read_csv(path)
    labels = df["label"].map({"neg": 0, "pos": 1})
    if labels.isna().any():
        raise ValueError("unexpected label value in movie_reviews.csv")
    return df["text"], labels
