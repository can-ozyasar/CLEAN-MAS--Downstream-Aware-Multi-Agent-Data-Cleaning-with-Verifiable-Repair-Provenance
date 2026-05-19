"""Data quality inspection signals for repair planning."""

from __future__ import annotations

import math

import pandas as pd

from clean_mas.utils.metadata import feature_columns


def _safe_float(value: object) -> float | None:
    try:
        if value is None or pd.isna(value):
            return None
        numeric = float(value)
        if math.isnan(numeric) or math.isinf(numeric):
            return None
        return numeric
    except Exception:
        return None


def _numeric_outlier_count(s: pd.Series, factor: float = 1.5) -> int:
    clean = s.dropna()
    if clean.empty:
        return 0
    q1 = clean.quantile(0.25)
    q3 = clean.quantile(0.75)
    iqr = q3 - q1
    if pd.isna(iqr) or iqr <= 0:
        return 0
    lower = q1 - factor * iqr
    upper = q3 + factor * iqr
    return int(((s < lower) | (s > upper)).sum())


def _normalize_category_label(value: object) -> str:
    text = str(value).strip().lower()
    for old in ["_", "-", "/", "\\"]:
        text = text.replace(old, " ")
    return " ".join(text.split())


def _category_variant_groups(s: pd.Series, max_groups: int = 10) -> list[dict]:
    if pd.api.types.is_numeric_dtype(s):
        return []
    groups: dict[str, set[str]] = {}
    for value in s.dropna().astype(str).unique().tolist():
        canonical = _normalize_category_label(value)
        if not canonical:
            continue
        groups.setdefault(canonical, set()).add(value)
    variants = []
    for canonical, values in groups.items():
        if len(values) <= 1:
            continue
        variants.append(
            {
                "canonical": canonical,
                "variants": sorted(values)[:8],
                "variant_count": len(values),
            }
        )
    variants.sort(key=lambda item: item["variant_count"], reverse=True)
    return variants[:max_groups]


def inspect_data_quality(X: pd.DataFrame, top_k: int = 12) -> dict:
    """Return cheap quality signals used by planner, ranker, and paper audit.

    The report is intentionally descriptive. It does not repair data by itself;
    it only makes missingness, outliers, duplicate rows, and category variants
    explicit for downstream planner prompts and analysis tables.
    """
    cols = feature_columns(X)
    n_rows = int(len(X))
    n_cells = max(1, n_rows * max(1, len(cols)))
    duplicate_rows = int(X[cols].duplicated().sum()) if cols else 0
    report = {
        "n_rows": n_rows,
        "n_columns": int(len(cols)),
        "duplicate_rows": duplicate_rows,
        "duplicate_row_rate": float(duplicate_rows / max(1, n_rows)),
        "columns": {},
        "top_issues": [],
    }

    for col in cols:
        s = X[col]
        missing_count = int(s.isna().sum())
        missing_rate = float(missing_count / max(1, n_rows))
        outlier_count = _numeric_outlier_count(s) if pd.api.types.is_numeric_dtype(s) else 0
        outlier_rate = float(outlier_count / max(1, n_rows))
        variant_groups = _category_variant_groups(s, max_groups=3)
        variant_count = int(sum(group["variant_count"] for group in variant_groups))
        quality_score = (
            3.0 * missing_rate
            + 2.0 * outlier_rate
            + 0.5 * min(1.0, variant_count / 10.0)
        )
        col_report = {
            "dtype": str(s.dtype),
            "missing_count": missing_count,
            "missing_rate": missing_rate,
            "outlier_count": outlier_count,
            "outlier_rate": outlier_rate,
            "category_variant_groups": variant_groups,
            "quality_score": float(quality_score),
        }
        report["columns"][col] = col_report

        if missing_count:
            report["top_issues"].append(
                {
                    "issue": "missing_values",
                    "column": col,
                    "severity": float(missing_rate),
                    "count": missing_count,
                    "suggested_operation": "impute_missing",
                }
            )
        if outlier_count:
            report["top_issues"].append(
                {
                    "issue": "numeric_outliers",
                    "column": col,
                    "severity": float(outlier_rate),
                    "count": outlier_count,
                    "suggested_operation": "cap_outliers",
                }
            )
        if variant_groups:
            report["top_issues"].append(
                {
                    "issue": "category_variants",
                    "column": col,
                    "severity": float(min(1.0, variant_count / max(1, s.nunique(dropna=True)))),
                    "count": variant_count,
                    "suggested_operation": "standardize_category",
                    "examples": variant_groups[:2],
                }
            )

    if duplicate_rows:
        report["top_issues"].append(
            {
                "issue": "duplicate_rows",
                "column": None,
                "severity": float(duplicate_rows / max(1, n_rows)),
                "count": duplicate_rows,
                "suggested_operation": "remove_duplicates",
            }
        )

    report["top_issues"].sort(key=lambda item: item["severity"], reverse=True)
    report["top_issues"] = report["top_issues"][:top_k]
    report["dataset_quality_score"] = _safe_float(
        sum(float(item["severity"]) for item in report["top_issues"]) / max(1, len(report["top_issues"]))
    )
    return report
