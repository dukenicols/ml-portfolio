"""The digits dataset, bundled with scikit-learn, as flattened image vectors.

1,797 handwritten digits (0-9), each an 8x8 grayscale image (16 gray levels),
flattened to a 64-feature vector. No download, no license question, finishes
in a few seconds on a CPU.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.datasets import load_digits


def load_digits_dataset() -> tuple[pd.DataFrame, str]:
    """1,797 images (8x8, flattened to 64 pixel columns), 10 balanced-ish digit classes."""
    bunch = load_digits(as_frame=True)
    df = bunch.frame.rename(columns={"target": "digit"})
    df["digit"] = df["digit"].astype(str)
    return df, "digit"


def load_digit_images() -> np.ndarray:
    """The same 1,797 samples as (N, 8, 8) arrays, for plotting a few examples."""
    return load_digits().images
