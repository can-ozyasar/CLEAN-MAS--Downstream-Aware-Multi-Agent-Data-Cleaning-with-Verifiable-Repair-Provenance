"""Pilot verifier for risky repair candidates."""

from __future__ import annotations

from typing import Callable

import pandas as pd

from clean_mas.verification.verifier import verifier_evaluate


PILOT_OPERATIONS = {"cap_outliers", "standardize_category", "remove_duplicates"}


def requires_pilot_verification(candidate: dict, operation_info: dict | None) -> bool:
    if not operation_info:
        return False
    operation = candidate.get("operation")
    if operation not in PILOT_OPERATIONS:
        return False
    weighted_edit_cost = float(operation_info.get("weighted_edit_cost", 0.0))
    cell_edit_rate = float(operation_info.get("cell_edit_rate", 0.0))
    row_drop_rate = float(operation_info.get("row_drop_rate", 0.0))
    changed_units = (
        int(operation_info.get("cell_edits", 0))
        + int(operation_info.get("rows_dropped", 0))
        + int(operation_info.get("label_changes", 0))
    )
    return (
        weighted_edit_cost >= 0.005
        or cell_edit_rate >= 0.005
        or row_drop_rate >= 0.01
        or changed_units >= 250
    )


def _sample_indices(y: pd.Series, max_rows: int, random_state: int = 42) -> list[int]:
    if len(y) <= max_rows:
        return list(y.index)
    frac = max_rows / max(1, len(y))
    sampled = (
        y.groupby(y, group_keys=False)
        .apply(lambda group: group.sample(max(1, int(round(len(group) * frac))), random_state=random_state))
        .index.tolist()
    )
    if len(sampled) > max_rows:
        sampled = pd.Index(sampled).to_series().sample(max_rows, random_state=random_state).tolist()
    return list(sampled)


def pilot_verifier_evaluate(
    X_before: pd.DataFrame,
    y_before: pd.Series,
    X_after: pd.DataFrame,
    y_after: pd.Series,
    X_validation: pd.DataFrame,
    y_validation: pd.Series,
    constraint_fn: Callable[[pd.DataFrame], dict[str, int]],
    operation_info: dict,
    model_type: str = "logreg",
    max_train_rows: int = 5000,
    max_validation_rows: int = 2500,
) -> dict:
    y_before_reset = y_before.reset_index(drop=True)
    y_after_reset = y_after.reset_index(drop=True)
    if len(y_after_reset) != len(y_before_reset):
        before_idx = _sample_indices(y_before_reset, max_train_rows, random_state=101)
        after_idx = _sample_indices(y_after_reset, max_train_rows, random_state=102)
    else:
        before_idx = _sample_indices(y_before_reset, max_train_rows, random_state=101)
        after_idx = before_idx

    val_idx = _sample_indices(y_validation.reset_index(drop=True), max_validation_rows, random_state=202)

    X_before_sample = X_before.reset_index(drop=True).iloc[before_idx].reset_index(drop=True)
    y_before_sample = y_before_reset.iloc[before_idx].reset_index(drop=True)
    X_after_sample = X_after.reset_index(drop=True).iloc[after_idx].reset_index(drop=True)
    y_after_sample = y_after_reset.iloc[after_idx].reset_index(drop=True)
    X_val_sample = X_validation.reset_index(drop=True).iloc[val_idx].reset_index(drop=True)
    y_val_sample = y_validation.reset_index(drop=True).iloc[val_idx].reset_index(drop=True)

    verification = verifier_evaluate(
        X_before_sample,
        y_before_sample,
        X_after_sample,
        y_after_sample,
        X_val_sample,
        y_val_sample,
        constraint_fn,
        operation_info,
        model_type=model_type,
    )
    verification["pilot_verification"] = True
    verification["pilot_train_rows"] = int(len(X_before_sample))
    verification["pilot_after_train_rows"] = int(len(X_after_sample))
    verification["pilot_validation_rows"] = int(len(X_val_sample))
    return verification
