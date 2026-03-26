"""Lightweight data-quality validation checks."""

from __future__ import annotations

import pandas as pd


REQUIRED_COLUMNS = [
    "creditscore", "geography", "gender", "age", "tenure",
    "balance", "numofproducts", "hascrcard", "isactivemember",
    "estimatedsalary",
]


def validate_data(df: pd.DataFrame, target: str = "exited") -> list[str]:
    """Run data-quality checks and return a list of issue strings.

    Checks
    ------
    1. Required columns exist.
    2. Target is binary {0, 1} with no unexpected values.
    3. Missing rates (warn if > 5 %).
    4. Duplicate rows.
    5. Numeric sanity ranges (age, credit score).
    """
    issues: list[str] = []

    missing_cols = [c for c in REQUIRED_COLUMNS + [target] if c not in df.columns]
    if missing_cols:
        issues.append(f"CRITICAL -- missing columns: {missing_cols}")

    unique_vals = df[target].dropna().unique()
    if not set(unique_vals).issubset({0, 1}):
        issues.append(f"CRITICAL -- target has unexpected values: {unique_vals}")

    miss = df.isnull().mean()
    high_miss = miss[miss > 0.05]
    if len(high_miss):
        issues.append(f"WARNING -- >5% missing: {dict(high_miss.round(3))}")

    n_dup = df.duplicated().sum()
    if n_dup > 0:
        issues.append(f"INFO -- {n_dup} duplicate rows ({n_dup / len(df) * 100:.1f}%)")

    if "age" in df.columns:
        bad_age = ((df["age"] < 0) | (df["age"] > 120)).sum()
        if bad_age:
            issues.append(f"WARNING -- {bad_age} rows with age outside [0, 120]")

    if "creditscore" in df.columns:
        bad_cs = ((df["creditscore"] < 300) | (df["creditscore"] > 900)).sum()
        if bad_cs:
            issues.append(f"WARNING -- {bad_cs} rows with credit score outside [300, 900]")

    for issue in issues:
        print(f"  - {issue}")
    if not issues:
        print("  [OK] All validation checks passed.")

    return issues
