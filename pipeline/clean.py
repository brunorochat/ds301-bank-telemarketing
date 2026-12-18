"""Clean the raw data, following the decisions from the exploratory analysis.

Two stages:

1. clean() fixes the data itself. Each step works row by row and learns nothing
   from the data, so it is safe to run before splitting into train and test.
2. make_preprocessor() builds the one-hot encoding and scaling. It learns from
   the data (category lists, means, standard deviations), so it must be fitted
   on the training set only, inside a scikit-learn Pipeline.
"""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

TARGET = "y"

CATEGORICAL = ["job", "marital", "education", "housing", "loan",
               "contact", "month", "day_of_week", "poutcome"]
NUMERIC = ["age", "campaign_log", "previous", "emp.var.rate", "cons.price.idx",
           "cons.conf.idx", "euribor3m", "nr.employed"]
BINARY = ["was_contacted_before", "default_unknown"]
FEATURES = CATEGORICAL + NUMERIC + BINARY


def clean(raw: pd.DataFrame) -> pd.DataFrame:
    """Apply the six cleaning steps. Returns a new DataFrame, rows still in date order."""
    df = raw.copy()

    # 1. Drop exact duplicate rows. This runs before dropping duration:
    #    without duration, 1,772 more rows look identical, but they are separate calls.
    df = df.drop_duplicates().reset_index(drop=True)

    # 2. Drop duration: call length is known only after the call, so it leaks the outcome.
    df = df.drop(columns="duration")

    # 3. pdays = 999 is a code for "not contacted before", not a number of days.
    df["was_contacted_before"] = (df["pdays"] != 999).astype(int)
    df = df.drop(columns="pdays")

    # 4. default has only 3 "yes" answers, so its information is whether the
    #    client declined to answer.
    df["default_unknown"] = (df["default"] == "unknown").astype(int)
    df = df.drop(columns="default")

    # 5. campaign is heavily right-skewed (median 2, max 56).
    #    log1p(x) = log(1 + x) keeps the order but shrinks the extremes.
    df["campaign_log"] = np.log1p(df["campaign"])
    df = df.drop(columns="campaign")

    # 6. Target as 0/1.
    df[TARGET] = (df[TARGET] == "yes").astype(int)

    # "unknown" in the other categorical columns stays as its own category.
    return df[FEATURES + [TARGET]]


MONTHS = ["jan", "feb", "mar", "apr", "may", "jun",
          "jul", "aug", "sep", "oct", "nov", "dec"]


def contact_year(df: pd.DataFrame, first_year: int = 2008) -> pd.Series:
    """The calendar year of each contact, rebuilt from the month column.

    The dataset has no year column, but its rows are in date order and every year
    has contacts, so a new year starts wherever the month number goes down
    (for example dec -> mar). Gives 2008, 2009 and 2010.
    """
    month = df["month"].map({m: i for i, m in enumerate(MONTHS)}).to_numpy()
    new_year = np.r_[0, np.cumsum(np.diff(month) < 0)]
    return pd.Series(first_year + new_year, index=df.index, name="year")


def make_preprocessor(exclude=()) -> ColumnTransformer:
    """One-hot encode categorical features and standardize numeric ones.

    Fit it on the training set only, for example as the first step of a Pipeline.
    The binary flags are already 0/1 and pass through unchanged. Columns named in
    exclude are dropped (used for feature selection).
    """
    def keep(columns):
        return [c for c in columns if c not in exclude]

    return ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), keep(CATEGORICAL)),
        ("num", StandardScaler(), keep(NUMERIC)),
        ("bin", "passthrough", keep(BINARY)),
    ])
