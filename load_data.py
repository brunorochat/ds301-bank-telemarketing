"""Load the UCI Bank Marketing dataset and print a short summary."""
from pathlib import Path

import pandas as pd

DATA_PATH = Path(__file__).parent / "DATABASE" / "bank-additional-full.csv"


def load_data() -> pd.DataFrame:
    return pd.read_csv(DATA_PATH, sep=";")


if __name__ == "__main__":
    df = load_data()
    print(f"Contacts: {len(df):,}")
    print(f"Features: {df.shape[1] - 1} (plus target 'y')")
    print(f"Subscribed: {(df['y'] == 'yes').mean():.1%}")
    print(df.head())
