"""Data cleaning and preprocessing for the bank telemarketing project.

The decisions come from the exploratory analysis in eda.ipynb.

Two stages:

1. clean() fixes the data itself. Each step works row by row and learns nothing
   from the data, so it is safe to run before splitting into train and test.
2. make_preprocessor() builds the one-hot encoding and scaling. It learns from
   the data (category lists, means, standard deviations), so it must be fitted
   on the training set only, inside a scikit-learn Pipeline.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

DATA_PATH = Path(__file__).parent / "DATABASE" / "bank-additional-full.csv"

TARGET = "y"

CATEGORICAL = ["job", "marital", "education", "housing", "loan",
               "contact", "month", "day_of_week", "poutcome"]
NUMERIC = ["age", "campaign_log", "previous", "emp.var.rate", "cons.price.idx",
           "cons.conf.idx", "euribor3m", "nr.employed"]
BINARY = ["was_contacted_before", "default_unknown"]
FEATURES = CATEGORICAL + NUMERIC + BINARY


def load_raw() -> pd.DataFrame:
    """The original dataset, unchanged. Rows are in date order."""
    return pd.read_csv(DATA_PATH, sep=";")


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Apply the cleaning steps chosen in the EDA. Keeps the rows in date order."""
    df = df.copy()

    # 1. Drop the 12 exact duplicate rows. This runs before dropping duration:
    #    without duration, 1,772 more rows look identical, but they are separate calls.
    df = df.drop_duplicates().reset_index(drop=True)

    # 2. Drop duration: call length is known only after the call, so it leaks the outcome.
    df = df.drop(columns="duration")

    # 3. pdays = 999 is a code for "not contacted before", not a number of days.
    #    Replace it with a yes/no flag.
    df["was_contacted_before"] = (df["pdays"] != 999).astype(int)
    df = df.drop(columns="pdays")

    # 4. default has only 3 "yes" answers, so its real information is whether the
    #    client declined to answer. Keep that as a flag.
    df["default_unknown"] = (df["default"] == "unknown").astype(int)
    df = df.drop(columns="default")

    # 5. campaign is heavily right-skewed (median 2, max 56). The log keeps the order
    #    but shrinks the extremes. log1p(x) = log(1 + x).
    df["campaign_log"] = np.log1p(df["campaign"])
    df = df.drop(columns="campaign")

    # 6. Target as 0/1.
    df[TARGET] = (df[TARGET] == "yes").astype(int)

    # "unknown" in the other categorical columns stays as its own category:
    # one-hot encoding gives it its own column.
    return df[FEATURES + [TARGET]]


def load_clean() -> pd.DataFrame:
    """The cleaned dataset, ready to split."""
    return clean(load_raw())


def make_preprocessor() -> ColumnTransformer:
    """One-hot encode categorical features and standardize numeric ones.

    Fit it on the training set only (for example as the first step of a Pipeline).
    The binary flags are already 0/1 and pass through unchanged.
    """
    return ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL),
        ("num", StandardScaler(), NUMERIC),
        ("bin", "passthrough", BINARY),
    ])


if __name__ == "__main__":
    raw = load_raw()
    df = load_clean()
    print(f"Raw:     {raw.shape[0]:,} rows x {raw.shape[1] - 1} features")
    print(f"Cleaned: {df.shape[0]:,} rows x {df.shape[1] - 1} features")
    print(f"Subscribed: {df[TARGET].mean():.1%}")
    X = make_preprocessor().fit_transform(df[FEATURES])
    print(f"After one-hot encoding: {X.shape[1]} model inputs")
