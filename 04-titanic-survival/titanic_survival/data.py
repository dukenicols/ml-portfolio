"""The Kaggle Titanic passenger manifest, as a tidy DataFrame with engineered
features.

891 passengers, mixed numeric/categorical columns, two columns with real
missing data (`Age`, `Embarked`) and one mostly missing (`Cabin`). The CSV in
`data/titanic.csv` was downloaded once from a public mirror and is committed
here so the project doesn't depend on a live URL at run time — see the
license note in this folder's README.
"""

from __future__ import annotations

import os

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
CSV_PATH = os.path.join(os.path.dirname(HERE), "data", "titanic.csv")

TITLE_MAP = {
    "Mr": "Mr",
    "Mrs": "Mrs",
    "Miss": "Miss",
    "Master": "Master",
    "Mlle": "Miss",
    "Ms": "Miss",
    "Mme": "Mrs",
}


def _extract_title(name: str) -> str:
    """'Braund, Mr. Owen Harris' -> 'Mr'; anything rare collapses to 'Rare'."""
    title = name.split(",")[1].split(".")[0].strip()
    return TITLE_MAP.get(title, "Rare")


def load_titanic_dataset() -> tuple[pd.DataFrame, str]:
    """891 passengers, engineered features, target `Survived` (0/1).

    - `Age`, `Fare`: missing values filled with the column median.
    - `Embarked`: 2 missing values filled with the mode (`S`).
    - `Cabin`, `Name`, `Ticket`, `PassengerId`: dropped (near-empty or free text),
      except `Name` is used first to derive `Title`.
    - `Title`: Mr/Mrs/Miss/Master/Rare, parsed from the name.
    - `FamilySize` = `SibSp` + `Parch` + 1; `IsAlone` = 1 if `FamilySize` == 1.
    """
    df = pd.read_csv(CSV_PATH)

    df["Title"] = df["Name"].map(_extract_title)
    df["FamilySize"] = df["SibSp"] + df["Parch"] + 1
    df["IsAlone"] = (df["FamilySize"] == 1).astype(int)

    df["Age"] = df["Age"].fillna(df["Age"].median())
    df["Fare"] = df["Fare"].fillna(df["Fare"].median())
    df["Embarked"] = df["Embarked"].fillna(df["Embarked"].mode().iloc[0])

    df = df.drop(columns=["PassengerId", "Name", "Ticket", "Cabin"])
    df["Survived"] = df["Survived"].astype(int)
    return df, "Survived"
