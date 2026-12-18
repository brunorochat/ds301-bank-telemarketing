"""One function per analytical question. Each returns tables or numbers, never charts.

The exploratory questions run on the raw data, because their job is to find the
problems that clean() fixes (duplicates, leakage, coded values).
"""
import numpy as np
import pandas as pd

CLIENT_COLUMNS = ["job", "education", "marital", "default", "housing", "loan"]
CAMPAIGN_COLUMNS = ["contact", "poutcome", "month", "day_of_week"]
NUMERIC_COLUMNS = ["age", "duration", "campaign", "pdays", "previous", "emp.var.rate",
                   "cons.price.idx", "cons.conf.idx", "euribor3m", "nr.employed"]
ECONOMIC_COLUMNS = ["emp.var.rate", "cons.price.idx", "cons.conf.idx",
                    "euribor3m", "nr.employed"]
CALENDAR_ORDER = {
    "month": ["mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"],
    "day_of_week": ["mon", "tue", "wed", "thu", "fri"],
}


def _subscribed(df: pd.DataFrame) -> pd.Series:
    """The target as 0/1, whether y is still "yes"/"no" or already cleaned."""
    y = df["y"]
    return y.astype(int) if pd.api.types.is_numeric_dtype(y) else (y == "yes").astype(int)


def _rate_table(group: pd.Series, subscribed: pd.Series) -> pd.DataFrame:
    """Subscription rate and number of contacts per group."""
    return (subscribed.groupby(group, observed=True)
            .agg(rate="mean", contacts="size"))


def data_quality(raw: pd.DataFrame) -> dict:
    """Q1. How clean is the data? Missing values, duplicates, hidden "unknown" values."""
    categorical = raw.drop(columns="y").select_dtypes(exclude="number").columns
    unknown = (raw[categorical] == "unknown").sum()
    unknown = unknown[unknown > 0].sort_values(ascending=False)
    return {
        "rows": len(raw),
        "features": raw.shape[1] - 1,
        "missing": int(raw.isna().sum().sum()),
        "duplicates": int(raw.duplicated().sum()),
        "unknown": pd.DataFrame({"rows": unknown, "share": unknown / len(raw)}),
        "rows_with_unknown": int((raw[categorical] == "unknown").any(axis=1).sum()),
    }


def target_balance(raw: pd.DataFrame) -> dict:
    """Q2. How imbalanced is the target, and what accuracy does always saying "no" get?"""
    counts = raw["y"].value_counts()
    rate = _subscribed(raw).mean()
    return {
        "counts": counts,
        "share": counts / len(raw),
        "rate": rate,
        "always_no_accuracy": 1 - rate,
    }


def numeric_distributions(raw: pd.DataFrame, bins: int = 40) -> dict:
    """Q3. How are the numeric features distributed? Summary, distinct values, histograms."""
    return {
        "summary": raw[NUMERIC_COLUMNS].describe().T,
        "distinct": raw[NUMERIC_COLUMNS].nunique(),
        "histograms": {c: np.histogram(raw[c], bins=bins) for c in NUMERIC_COLUMNS},
        "pdays_999_share": (raw["pdays"] == 999).mean(),
        "previous_zero_share": (raw["previous"] == 0).mean(),
        "campaign_quantiles": raw["campaign"].quantile([0.5, 0.9, 0.99]),
    }


def rate_by_category(raw: pd.DataFrame, columns=None) -> dict:
    """Q4. How does the subscription rate vary across each categorical feature?

    Month and day of week keep calendar order; other columns are sorted by rate.
    """
    columns = columns or CLIENT_COLUMNS + CAMPAIGN_COLUMNS
    subscribed = _subscribed(raw)
    tables = {}
    for col in columns:
        table = _rate_table(raw[col], subscribed)
        order = CALENDAR_ORDER.get(col)
        tables[col] = table.loc[order] if order else table.sort_values("rate", ascending=False)
    return tables


def rate_by_numeric(raw: pd.DataFrame) -> dict:
    """Q5. How does the subscription rate vary with age, number of calls and previous contact?"""
    subscribed = _subscribed(raw)
    age_group = pd.cut(raw["age"], [16, 25, 30, 40, 50, 60, 100],
                       labels=["17-25", "26-30", "31-40", "41-50", "51-60", "61+"])
    calls = pd.cut(raw["campaign"].clip(upper=10), [0, 1, 2, 3, 4, 6, 10],
                   labels=["1", "2", "3", "4", "5-6", "7+"])
    contacted = raw["pdays"].ne(999).map({False: "never", True: "contacted before"})
    return {
        "age_group": _rate_table(age_group, subscribed),
        "campaign": _rate_table(calls, subscribed),
        "previous_contact": _rate_table(contacted, subscribed).loc[["never", "contacted before"]],
    }


def correlations(raw: pd.DataFrame, redundant_at: float = 0.9) -> dict:
    """Q6. Which numeric features predict the target, and which ones repeat each other?"""
    data = raw[NUMERIC_COLUMNS].assign(target=_subscribed(raw))
    matrix = data.corr()
    with_target = matrix["target"].drop("target").sort_values(key=abs, ascending=False)
    features = matrix.drop(index="target", columns="target")
    upper = features.where(np.triu(np.ones(features.shape, dtype=bool), k=1))
    pairs = upper.stack().loc[lambda s: s.abs() >= redundant_at].sort_values(ascending=False)
    return {"matrix": matrix, "with_target": with_target, "redundant_pairs": pairs}


def duration_leakage(raw: pd.DataFrame, cap: int = 1500, bins: int = 60) -> dict:
    """Q7. Does call duration give away the outcome?

    Duration is known only after the call, so a strong link here means leakage.
    """
    subscribed = _subscribed(raw)
    edges = np.linspace(0, cap, bins + 1)
    histograms = {
        label: np.histogram(raw.loc[subscribed == value, "duration"].clip(upper=cap),
                            bins=edges, density=True)[0]
        for label, value in [("no", 0), ("yes", 1)]
    }
    return {
        "correlation": raw["duration"].corr(subscribed),
        "median_seconds": raw.groupby(subscribed)["duration"].median().rename({0: "no", 1: "yes"}),
        "histograms": histograms,
        "edges": edges,
    }


def drift_over_time(raw: pd.DataFrame, n_blocks: int = 10, test_share: float = 0.2) -> dict:
    """Q8. Does the subscription rate change over time?

    Rows are in date order, so equal blocks of rows work as a time axis.
    """
    block = np.arange(len(raw)) * n_blocks // len(raw) + 1
    subscribed = _subscribed(raw)
    blocks = pd.DataFrame({
        "rate": subscribed.groupby(block).mean(),
        "euribor3m": raw["euribor3m"].groupby(block).mean(),
    }).rename_axis("block")
    cut = int(len(raw) * (1 - test_share))
    return {
        "blocks": blocks,
        "train_rate": subscribed.iloc[:cut].mean(),
        "test_rate": subscribed.iloc[cut:].mean(),
    }


def cleaning_summary(raw: pd.DataFrame, cleaned: pd.DataFrame) -> dict:
    """Q9. What did cleaning change?"""
    return {
        "rows_before": len(raw),
        "rows_after": len(cleaned),
        "features_before": raw.shape[1] - 1,
        "features_after": cleaned.shape[1] - 1,
        "dropped_columns": sorted(set(raw.columns) - set(cleaned.columns)),
        "new_columns": sorted(set(cleaned.columns) - set(raw.columns)),
        "rate_after": cleaned["y"].mean(),
        "campaign_skew": (raw["campaign"].skew(), cleaned["campaign_log"].skew()),
        "missing_after": int(cleaned.isna().sum().sum()),
    }
