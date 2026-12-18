"""Load the raw UCI Bank Marketing data."""
from pathlib import Path

import pandas as pd

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
RAW_FILE = DATA_DIR / "bank-additional-full.csv"

EXPECTED_COLUMNS = [
    "age", "job", "marital", "education", "default", "housing", "loan",
    "contact", "month", "day_of_week", "duration", "campaign", "pdays",
    "previous", "poutcome", "emp.var.rate", "cons.price.idx", "cons.conf.idx",
    "euribor3m", "nr.employed", "y",
]


def load_raw(path: Path = RAW_FILE) -> pd.DataFrame:
    """Read the raw dataset, unchanged. Rows are in date order (May 2008 to Nov 2010).

    The file is separated by semicolons. Raises ValueError if any expected
    column is missing, which also catches reading it with the wrong separator.
    """
    df = pd.read_csv(path, sep=";")
    missing = [c for c in EXPECTED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"{path} is missing columns: {missing}")
    return df
