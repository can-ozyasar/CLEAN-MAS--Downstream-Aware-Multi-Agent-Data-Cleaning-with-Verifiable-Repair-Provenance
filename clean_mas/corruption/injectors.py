"""Synthetic corruption functions with cell-level logs."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from clean_mas.config import CLEANMAS_ROW_ID
from clean_mas.utils.metadata import feature_columns


def _json_value(value: Any) -> Any:
    if pd.isna(value):
        return None
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    return value


def _stable_row_id(X: pd.DataFrame, index_value: Any) -> int:
    if CLEANMAS_ROW_ID in X.columns:
        return int(X.at[index_value, CLEANMAS_ROW_ID])
    return int(index_value)


def inject_missing_values(
    X: pd.DataFrame,
    columns: list[str],
    rate: float = 0.1,
    seed: int = 42,
) -> tuple[pd.DataFrame, list[dict]]:
    rng = np.random.default_rng(seed)
    X_dirty = X.copy()
    logs: list[dict] = []

    for col in columns:
        if col not in X_dirty.columns:
            continue
        valid_idx = X_dirty.index[X_dirty[col].notna()].to_numpy()
        if len(valid_idx) == 0:
            continue
        size = max(1, int(len(valid_idx) * rate))
        selected = rng.choice(valid_idx, size=min(size, len(valid_idx)), replace=False)
        for i in selected:
            old_value = X_dirty.at[i, col]
            X_dirty.at[i, col] = np.nan
            logs.append(
                {
                    "row_id": _stable_row_id(X_dirty, i),
                    "column": col,
                    "error_type": "missing_value",
                    "old_value": _json_value(old_value),
                    "corrupted_value": None,
                    "corruption_seed": seed,
                    "log_level": "cell",
                }
            )
    return X_dirty, logs


def inject_categorical_inconsistency(
    X: pd.DataFrame,
    column: str,
    mappings: dict[Any, Any],
    rate: float = 0.15,
    seed: int = 42,
) -> tuple[pd.DataFrame, list[dict]]:
    rng = np.random.default_rng(seed)
    X_dirty = X.copy()
    logs: list[dict] = []

    if column not in X_dirty.columns:
        return X_dirty, logs

    valid_idx = X_dirty.index[X_dirty[column].isin(list(mappings.keys()))].to_numpy()
    if len(valid_idx) == 0:
        return X_dirty, logs

    size = max(1, int(len(valid_idx) * rate))
    selected = rng.choice(valid_idx, size=min(size, len(valid_idx)), replace=False)
    for i in selected:
        old_value = X_dirty.at[i, column]
        new_value = mappings.get(old_value, old_value)
        if old_value == new_value:
            continue
        X_dirty.at[i, column] = new_value
        logs.append(
            {
                "row_id": _stable_row_id(X_dirty, i),
                "column": column,
                "error_type": "categorical_inconsistency",
                "old_value": _json_value(old_value),
                "corrupted_value": _json_value(new_value),
                "corruption_seed": seed,
                "log_level": "cell",
            }
        )
    return X_dirty, logs


def inject_numeric_outliers(
    X: pd.DataFrame,
    column: str,
    rate: float = 0.03,
    multiplier: float = 5.0,
    seed: int = 42,
) -> tuple[pd.DataFrame, list[dict]]:
    rng = np.random.default_rng(seed)
    X_dirty = X.copy()
    logs: list[dict] = []

    if column not in X_dirty.columns or not pd.api.types.is_numeric_dtype(X_dirty[column]):
        return X_dirty, logs

    valid_idx = X_dirty.index[X_dirty[column].notna()].to_numpy()
    if len(valid_idx) == 0:
        return X_dirty, logs

    size = max(1, int(len(valid_idx) * rate))
    selected = rng.choice(valid_idx, size=min(size, len(valid_idx)), replace=False)
    for i in selected:
        old_value = X_dirty.at[i, column]
        new_value = old_value * multiplier
        X_dirty.at[i, column] = new_value
        logs.append(
            {
                "row_id": _stable_row_id(X_dirty, i),
                "column": column,
                "error_type": "numeric_outlier",
                "old_value": _json_value(old_value),
                "corrupted_value": _json_value(new_value),
                "corruption_seed": seed,
                "log_level": "cell",
            }
        )
    return X_dirty, logs


def inject_duplicates(
    X: pd.DataFrame,
    y: pd.Series,
    rate: float = 0.03,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.Series, list[dict]]:
    rng = np.random.default_rng(seed)
    X_base = X.reset_index(drop=True).copy()
    y_base = y.reset_index(drop=True).copy()
    n_dup = max(1, int(len(X_base) * rate))
    selected = rng.choice(X_base.index.to_numpy(), size=min(n_dup, len(X_base)), replace=False)

    X_dup = X_base.loc[selected].copy()
    y_dup = y_base.loc[selected].copy()
    X_dirty = pd.concat([X_base, X_dup], axis=0).reset_index(drop=True)
    y_dirty = pd.concat([y_base, y_dup], axis=0).reset_index(drop=True)

    logs = [
        {
            "row_position": int(len(X_base) + offset),
            "source_row_position": int(source_idx),
            "source_row_id": _stable_row_id(X_base, source_idx),
            "error_type": "duplicate_row",
            "corruption_seed": seed,
            "log_level": "row",
        }
        for offset, source_idx in enumerate(selected)
    ]
    return X_dirty, y_dirty, logs


def make_adult_dirty_train(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    seed: int,
) -> tuple[pd.DataFrame, pd.Series, list[dict]]:
    """Create the V1 Adult dirty training split."""
    X_dirty = X_train.reset_index(drop=True).copy()
    y_dirty = y_train.reset_index(drop=True).copy()
    logs: list[dict] = []

    X_dirty, c1 = inject_missing_values(
        X_dirty,
        columns=[c for c in ["workclass", "occupation"] if c in X_dirty.columns],
        rate=0.08,
        seed=seed + 1,
    )
    logs.extend(c1)

    adult_workclass_noise = {
        "Private": "private",
        "Self-emp-not-inc": "Self emp not inc",
        "Federal-gov": "Federal government",
        "Local-gov": "Local government",
    }
    X_dirty, c2 = inject_categorical_inconsistency(
        X_dirty,
        column="workclass",
        mappings=adult_workclass_noise,
        rate=0.10,
        seed=seed + 2,
    )
    logs.extend(c2)

    if "age" in X_dirty.columns:
        X_dirty, c3 = inject_numeric_outliers(
            X_dirty,
            column="age",
            rate=0.02,
            multiplier=5.0,
            seed=seed + 3,
        )
        logs.extend(c3)

    X_dirty, y_dirty, c4 = inject_duplicates(X_dirty, y_dirty, rate=0.03, seed=seed + 4)
    logs.extend(c4)

    return X_dirty.reset_index(drop=True), y_dirty.reset_index(drop=True), logs


def _make_variant(value: Any) -> str:
    text = str(value)
    if any(ch.isalpha() for ch in text):
        variant = text.lower()
        if variant != text:
            return variant
        return text.upper()
    return f"{text} "


def create_simple_categorical_noise_mapping(
    X: pd.DataFrame,
    column: str,
    max_values: int = 4,
) -> dict[Any, str]:
    values = X[column].dropna().value_counts().head(max_values).index.tolist()
    mapping: dict[Any, str] = {}
    for value in values:
        variant = _make_variant(value)
        if variant != value:
            mapping[value] = variant
    return mapping


def make_generic_dirty_train(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    seed: int,
    missing_rate: float = 0.08,
    categorical_rate: float = 0.10,
    outlier_rate: float = 0.02,
    duplicate_rate: float = 0.03,
) -> tuple[pd.DataFrame, pd.Series, list[dict]]:
    """Create a controlled dirty training split for generic tabular datasets."""
    X_dirty = X_train.reset_index(drop=True).copy()
    y_dirty = y_train.reset_index(drop=True).copy()
    logs: list[dict] = []
    cols = feature_columns(X_dirty)
    X_features = X_dirty[cols]
    categorical_cols = X_features.select_dtypes(include=["object", "category", "bool"]).columns.tolist()
    numeric_cols = X_features.select_dtypes(include=["int64", "float64", "int32", "float32"]).columns.tolist()

    missing_cols = categorical_cols[:2] if categorical_cols else numeric_cols[:2]
    if missing_cols:
        X_dirty, c1 = inject_missing_values(
            X_dirty,
            columns=missing_cols,
            rate=missing_rate,
            seed=seed + 1,
        )
        logs.extend(c1)

    if categorical_cols:
        cat_col = categorical_cols[0]
        mapping = create_simple_categorical_noise_mapping(X_dirty, cat_col)
        if mapping:
            X_dirty, c2 = inject_categorical_inconsistency(
                X_dirty,
                column=cat_col,
                mappings=mapping,
                rate=categorical_rate,
                seed=seed + 2,
            )
            logs.extend(c2)

    if numeric_cols:
        X_dirty, c3 = inject_numeric_outliers(
            X_dirty,
            column=numeric_cols[0],
            rate=outlier_rate,
            multiplier=5.0,
            seed=seed + 3,
        )
        logs.extend(c3)

    X_dirty, y_dirty, c4 = inject_duplicates(X_dirty, y_dirty, rate=duplicate_rate, seed=seed + 4)
    logs.extend(c4)
    return X_dirty.reset_index(drop=True), y_dirty.reset_index(drop=True), logs
