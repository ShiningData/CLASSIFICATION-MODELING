"""Feature engineering helpers and train/val/test splitting."""

from __future__ import annotations

import pandas as pd
from sklearn.model_selection import train_test_split

RANDOM_STATE = 42


def split_data(
    df: pd.DataFrame,
    target: str = "exited",
    test_size: float = 0.20,
    val_size: float = 0.20,
    random_state: int = RANDOM_STATE,
):
    """Stratified three-way split (train / validation / test).

    Parameters
    ----------
    df : pd.DataFrame
    target : column name for the label
    test_size : fraction held out for final evaluation
    val_size : fraction of *total* data used for tuning / threshold decisions

    Returns
    -------
    X_train, X_val, X_test, y_train, y_val, y_test
    """
    X = df.drop(columns=[target])
    y = df[target]

    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=random_state,
    )
    # val_size as fraction of total → adjusted fraction of remaining data
    val_frac_of_remaining = val_size / (1 - test_size)
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=val_frac_of_remaining,
        stratify=y_temp, random_state=random_state,
    )
    return X_train, X_val, X_test, y_train, y_val, y_test


def get_feature_names_from_pipeline(pipeline, num_features, cat_features):
    """Extract feature names after preprocessing (including OHE columns)."""
    preprocessor = pipeline.named_steps["preprocessor"]
    cat_encoded = (
        preprocessor.named_transformers_["cat"]
        .named_steps["encoder"]
        .get_feature_names_out(cat_features)
        .tolist()
    )
    return num_features + cat_encoded
