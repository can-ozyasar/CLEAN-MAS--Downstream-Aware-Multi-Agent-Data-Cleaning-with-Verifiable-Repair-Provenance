"""Deterministic schema/profile report."""

from __future__ import annotations

import pandas as pd

from clean_mas.utils.metadata import feature_columns


def profile_dataset(X: pd.DataFrame, top_k: int = 10) -> dict:
    cols = feature_columns(X)
    report = {"n_rows": int(len(X)), "n_columns": int(len(cols)), "columns": {}}
    for col in cols:
        s = X[col]
        col_report = {
            "dtype": str(s.dtype),
            "missing_count": int(s.isna().sum()),
            "missing_rate": float(s.isna().mean()),
            "n_unique": int(s.nunique(dropna=True)),
        }
        if pd.api.types.is_numeric_dtype(s):
            col_report.update(
                {
                    "min": float(s.min()) if s.notna().any() else None,
                    "max": float(s.max()) if s.notna().any() else None,
                    "mean": float(s.mean()) if s.notna().any() else None,
                    "std": float(s.std()) if s.notna().any() else None,
                    "q1": float(s.quantile(0.25)) if s.notna().any() else None,
                    "q3": float(s.quantile(0.75)) if s.notna().any() else None,
                }
            )
        else:
            col_report["top_values"] = (
                s.value_counts(dropna=False).head(top_k).astype(str).to_dict()
            )
        report["columns"][col] = col_report
    return report
