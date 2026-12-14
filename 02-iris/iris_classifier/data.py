"""The Iris dataset, bundled with scikit-learn, as a tidy DataFrame.

150 rows, 4 numeric measurements, 3 balanced classes (50 each). No download,
no license question, finishes in well under a second on a CPU.
"""

from __future__ import annotations

import pandas as pd
from sklearn.datasets import load_iris


def load_iris_dataset() -> tuple[pd.DataFrame, str]:
    """150 flowers, 4 petal/sepal measurements, 3 species to classify."""
    data = load_iris(as_frame=True)
    df = data.frame.rename(columns={"target": "species"})
    df["species"] = df["species"].map(dict(enumerate(data.target_names)))
    return df, "species"
