"""Closed repair operation library for CLEAN-MAS V1."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from clean_mas.utils.metadata import feature_columns, is_metadata_column


def _base_info(
    operation: str,
    n_rows_before: int,
    n_cols: int,
    cell_edits: int = 0,
    rows_dropped: int = 0,
    label_changes: int = 0,
    **extra: Any,
) -> dict:
    total_cells = max(1, n_rows_before * max(1, n_cols))
    info = {
        "operation": operation,
        "cell_edits": int(cell_edits),
        "rows_dropped": int(rows_dropped),
        "label_changes": int(label_changes),
        "cell_edit_rate": float(cell_edits / total_cells),
        "row_drop_rate": float(rows_dropped / max(1, n_rows_before)),
        "label_change_rate": float(label_changes / max(1, n_rows_before)),
    }
    info.update(extra)
    return info


def compute_weighted_edit_cost(info: dict) -> float:
    return float(
        1.0 * info.get("cell_edit_rate", 0.0)
        + 5.0 * info.get("row_drop_rate", 0.0)
        + 20.0 * info.get("label_change_rate", 0.0)
    )


def _feature_col_count(X: pd.DataFrame) -> int:
    return max(1, len(feature_columns(X)))


def op_impute_missing(
    X: pd.DataFrame,
    y: pd.Series,
    column: str,
    strategy: str = "most_frequent",
) -> tuple[pd.DataFrame, pd.Series, dict]:
    if column not in X.columns:
        raise ValueError(f"Unknown column for impute_missing: {column}")
    if is_metadata_column(column):
        raise ValueError(f"impute_missing cannot target metadata column: {column}")
    X_new = X.copy()
    before_missing = int(X_new[column].isna().sum())

    if before_missing == 0:
        value = None
    elif strategy == "most_frequent":
        mode = X_new[column].mode(dropna=True)
        value = mode.iloc[0] if len(mode) else ""
    elif strategy == "median":
        value = X_new[column].median()
    elif strategy == "mean":
        value = X_new[column].mean()
    else:
        raise ValueError(f"Unsupported imputation strategy: {strategy}")

    if before_missing > 0:
        X_new[column] = X_new[column].fillna(value)
    after_missing = int(X_new[column].isna().sum())
    cell_edits = before_missing - after_missing

    info = _base_info(
        "impute_missing",
        n_rows_before=len(X),
        n_cols=_feature_col_count(X),
        cell_edits=cell_edits,
        column=column,
        strategy=strategy,
        imputed_value=None if value is None else str(value),
        missing_before=before_missing,
        missing_after=after_missing,
    )
    info["weighted_edit_cost"] = compute_weighted_edit_cost(info)
    return X_new, y.copy(), info


def op_standardize_category(
    X: pd.DataFrame,
    y: pd.Series,
    column: str,
    mapping: dict[Any, Any],
) -> tuple[pd.DataFrame, pd.Series, dict]:
    if column not in X.columns:
        raise ValueError(f"Unknown column for standardize_category: {column}")
    if is_metadata_column(column):
        raise ValueError(f"standardize_category cannot target metadata column: {column}")
    X_new = X.copy()
    before = X_new[column].copy()
    if not pd.api.types.is_numeric_dtype(before):
        mapping = {key: str(value) for key, value in mapping.items()}
    X_new[column] = X_new[column].replace(mapping)
    changed = before.ne(X_new[column]) & ~(before.isna() & X_new[column].isna())
    cell_edits = int(changed.sum())

    info = _base_info(
        "standardize_category",
        n_rows_before=len(X),
        n_cols=_feature_col_count(X),
        cell_edits=cell_edits,
        column=column,
        mapping={str(k): str(v) for k, v in mapping.items()},
    )
    info["weighted_edit_cost"] = compute_weighted_edit_cost(info)
    return X_new, y.copy(), info


def op_remove_duplicates(
    X: pd.DataFrame,
    y: pd.Series,
) -> tuple[pd.DataFrame, pd.Series, dict]:
    before_n = len(X)
    df = X.copy().reset_index(drop=True)
    df["__target__"] = y.reset_index(drop=True).values
    duplicate_subset = feature_columns(X) + ["__target__"]
    df_new = df.drop_duplicates(subset=duplicate_subset).reset_index(drop=True)
    rows_dropped = before_n - len(df_new)

    y_new = df_new["__target__"].copy()
    X_new = df_new.drop(columns=["__target__"]).copy()

    info = _base_info(
        "remove_duplicates",
        n_rows_before=before_n,
        n_cols=_feature_col_count(X),
        cell_edits=0,
        rows_dropped=rows_dropped,
        removed_cell_count=int(rows_dropped * _feature_col_count(X)),
    )
    info["weighted_edit_cost"] = compute_weighted_edit_cost(info)
    return X_new.reset_index(drop=True), y_new.reset_index(drop=True), info


def op_cap_outliers_iqr(
    X: pd.DataFrame,
    y: pd.Series,
    column: str,
    factor: float = 1.5,
) -> tuple[pd.DataFrame, pd.Series, dict]:
    if column not in X.columns:
        raise ValueError(f"Unknown column for cap_outliers: {column}")
    if is_metadata_column(column):
        raise ValueError(f"cap_outliers cannot target metadata column: {column}")
    if not pd.api.types.is_numeric_dtype(X[column]):
        raise ValueError(f"cap_outliers requires numeric column: {column}")

    X_new = X.copy()
    q1 = X_new[column].quantile(0.25)
    q3 = X_new[column].quantile(0.75)
    iqr = q3 - q1
    lower = q1 - factor * iqr
    upper = q3 + factor * iqr
    before = X_new[column].copy()
    X_new[column] = X_new[column].clip(lower, upper)
    changed = before.ne(X_new[column]) & ~(before.isna() & X_new[column].isna())
    cell_edits = int(changed.sum())

    info = _base_info(
        "cap_outliers",
        n_rows_before=len(X),
        n_cols=_feature_col_count(X),
        cell_edits=cell_edits,
        column=column,
        lower=float(lower),
        upper=float(upper),
        factor=float(factor),
    )
    info["weighted_edit_cost"] = compute_weighted_edit_cost(info)
    return X_new, y.copy(), info


def op_flag_label_noise(
    X: pd.DataFrame,
    y: pd.Series,
    suspicious_indices: list[int],
) -> tuple[pd.DataFrame, pd.Series, dict]:
    flags = pd.Series(False, index=X.index)
    for idx in suspicious_indices:
        if idx in flags.index:
            flags.loc[idx] = True
    info = _base_info(
        "flag_label_noise",
        n_rows_before=len(X),
        n_cols=_feature_col_count(X),
        cell_edits=0,
        flagged_count=int(flags.sum()),
        flagged_indices=[int(i) for i in flags.index[flags].tolist()],
    )
    info["weighted_edit_cost"] = compute_weighted_edit_cost(info)
    return X.copy(), y.copy(), info


def op_harmful_collapse_numeric_to_median(
    X: pd.DataFrame,
    y: pd.Series,
    column: str,
) -> tuple[pd.DataFrame, pd.Series, dict]:
    """Intentionally harmful candidate used to test Verifier rejection."""
    if column not in X.columns or not pd.api.types.is_numeric_dtype(X[column]):
        raise ValueError(f"harmful median collapse requires numeric column: {column}")
    if is_metadata_column(column):
        raise ValueError(f"harmful median collapse cannot target metadata column: {column}")
    X_new = X.copy()
    before = X_new[column].copy()
    median = X_new[column].median()
    X_new[column] = median
    changed = before.ne(X_new[column]) & ~(before.isna() & X_new[column].isna())
    cell_edits = int(changed.sum())
    info = _base_info(
        "harmful_collapse_numeric_to_median",
        n_rows_before=len(X),
        n_cols=_feature_col_count(X),
        cell_edits=cell_edits,
        column=column,
        median=float(median),
        intentionally_harmful=True,
    )
    info["weighted_edit_cost"] = compute_weighted_edit_cost(info)
    return X_new, y.copy(), info


def execute_repair_candidate(
    X: pd.DataFrame,
    y: pd.Series,
    candidate: dict,
) -> tuple[pd.DataFrame, pd.Series, dict]:
    operation = candidate.get("operation")
    column = candidate.get("column")
    params = candidate.get("parameters") or {}

    if operation == "impute_missing":
        return op_impute_missing(X, y, column=column, strategy=params.get("strategy", "most_frequent"))
    if operation == "standardize_category":
        return op_standardize_category(X, y, column=column, mapping=params.get("mapping", {}))
    if operation == "remove_duplicates":
        return op_remove_duplicates(X, y)
    if operation == "cap_outliers":
        return op_cap_outliers_iqr(X, y, column=column, factor=float(params.get("factor", 1.5)))
    if operation == "flag_label_noise":
        return op_flag_label_noise(X, y, suspicious_indices=params.get("suspicious_indices", []))
    if operation == "harmful_collapse_numeric_to_median":
        return op_harmful_collapse_numeric_to_median(X, y, column=column)

    raise ValueError(f"Unsupported operation: {operation}")
