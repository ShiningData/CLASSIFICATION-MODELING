"""Data ingestion — repeatable loading and column normalization."""

import pandas as pd
from pathlib import Path


def load_data(path: str | Path) -> pd.DataFrame:
    """Read the churn CSV, normalize column names, and drop ID-like columns.

    Parameters
    ----------
    path : str or Path
        Path to the raw CSV file.

    Returns
    -------
    pd.DataFrame
        Cleaned dataframe ready for validation and modelling.
    """
    df = pd.read_csv(path)
    df.columns = df.columns.str.strip().str.lower().str.replace(" ", "_", regex=False)

    id_cols = ["id", "customerid", "surname"]
    df.drop(columns=[c for c in id_cols if c in df.columns], inplace=True)
    return df
