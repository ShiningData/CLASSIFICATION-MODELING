"""Preprocessing pipeline — ColumnTransformer with numeric & categorical branches."""

from __future__ import annotations

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def build_preprocessor(
    num_features: list[str],
    cat_features: list[str],
) -> ColumnTransformer:
    """Build a ColumnTransformer: impute+scale numerics, one-hot encode categoricals.

    This single object is used inside every sklearn Pipeline so that training
    and inference apply *identical* transforms — preventing train-serve skew.
    """
    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    return ColumnTransformer([
        ("num", numeric_pipeline, num_features),
        ("cat", categorical_pipeline, cat_features),
    ])


def get_feature_lists(df, target: str = "exited"):
    """Return (numeric_features, categorical_features) lists from a dataframe."""
    num_features = df.select_dtypes(include="number").columns.drop(target).tolist()
    cat_features = df.select_dtypes(include="object").columns.tolist()
    return num_features, cat_features
