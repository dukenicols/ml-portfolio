"""Load and clean the IBM Telco Customer Churn dataset used by this project.

The CSV is IBM's public "Telco Customer Churn" sample dataset (used widely
in Watson Analytics and ML tutorials), downloaded once from the
`IBM/telco-customer-churn-on-icp4d` GitHub mirror and committed to
``data/telco_customer_churn.csv`` so the project doesn't depend on a live
download at run time. See the README for the license note.
"""

from __future__ import annotations

import os

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(os.path.dirname(HERE), "data", "telco_customer_churn.csv")

TARGET = "Churn"
DROP_COLUMNS = ["customerID"]


def load_churn_dataset(path: str = DATA_PATH) -> pd.DataFrame:
    """Return a cleaned dataframe: numeric `TotalCharges`, 0/1 `Churn`, no ID column.

    `TotalCharges` is stored as text in the source CSV and is blank for the
    11 customers with `tenure == 0` (brand-new accounts with no bill yet).
    Those rows carry no churn signal from billing history, so they're
    dropped rather than imputed.
    """
    df = pd.read_csv(path)
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df = df.dropna(subset=["TotalCharges"]).reset_index(drop=True)
    df[TARGET] = df[TARGET].map({"No": 0, "Yes": 1})
    if df[TARGET].isna().any():
        raise ValueError("unexpected value in Churn column")
    return df.drop(columns=DROP_COLUMNS)
