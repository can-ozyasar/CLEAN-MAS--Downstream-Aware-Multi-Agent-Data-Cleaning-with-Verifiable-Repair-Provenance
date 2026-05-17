"""Dataset constraints."""

from __future__ import annotations

import pandas as pd


def adult_constraints(X: pd.DataFrame) -> dict[str, int]:
    violations: dict[str, int] = {}
    if "age" in X.columns and pd.api.types.is_numeric_dtype(X["age"]):
        violations["age_negative_or_too_high"] = int(((X["age"] < 0) | (X["age"] > 100)).sum())
    if "hours-per-week" in X.columns and pd.api.types.is_numeric_dtype(X["hours-per-week"]):
        violations["hours_invalid"] = int(
            ((X["hours-per-week"] < 0) | (X["hours-per-week"] > 100)).sum()
        )
    return violations


def generic_numeric_constraints(X: pd.DataFrame) -> dict[str, int]:
    """Conservative numeric extreme-value constraints for generic V2 datasets."""
    violations: dict[str, int] = {}
    for col in X.select_dtypes(include=["int64", "float64", "int32", "float32"]).columns:
        if col.startswith("__cleanmas_"):
            continue
        s = X[col].dropna()
        if s.empty:
            violations[f"{col}_extreme_outlier"] = 0
            continue
        q1 = s.quantile(0.25)
        q3 = s.quantile(0.75)
        iqr = q3 - q1
        if iqr == 0:
            violations[f"{col}_extreme_outlier"] = 0
            continue
        lower = q1 - 5 * iqr
        upper = q3 + 5 * iqr
        violations[f"{col}_extreme_outlier"] = int(((X[col] < lower) | (X[col] > upper)).sum())
    return violations


def constraint_violation_count(report: dict[str, int]) -> int:
    return int(sum(report.values()))
