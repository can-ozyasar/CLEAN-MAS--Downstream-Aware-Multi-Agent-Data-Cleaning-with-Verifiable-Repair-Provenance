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


def constraint_violation_count(report: dict[str, int]) -> int:
    return int(sum(report.values()))

