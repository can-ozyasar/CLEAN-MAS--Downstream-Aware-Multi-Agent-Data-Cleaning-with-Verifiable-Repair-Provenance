"""Repair quality metrics based on cell-level corruption logs."""

from __future__ import annotations

from typing import Any

import pandas as pd

from clean_mas.config import CLEANMAS_ROW_ID
from clean_mas.utils.metadata import feature_columns


def _same_value(left: Any, right: Any) -> bool:
    if pd.isna(left) and pd.isna(right):
        return True
    return left == right


def compute_cell_intervention_metrics(
    X_dirty: pd.DataFrame,
    X_repaired: pd.DataFrame,
    corruption_log: list[dict],
) -> dict:
    """Compute V1.2 cell-level repair/intervention metrics.

    This metric asks whether the system changed cells that were actually
    corrupted. It intentionally excludes row-level duplicate logs.

    Notes:
    - Duplicate removal is a row-level operation and is not counted here.
    - Exact value restoration is reported separately because imputation may
      make a useful repair without recovering the original hidden value.
    """
    corrupted_cells = {
        (int(entry["row_id"]), str(entry["column"]))
        for entry in corruption_log
        if entry.get("log_level") == "cell" and "row_id" in entry and "column" in entry
    }

    common_cols = [
        col for col in feature_columns(X_dirty) if col in feature_columns(X_repaired)
    ]
    changed_cells: set[tuple[int, str]] = set()

    if CLEANMAS_ROW_ID in X_dirty.columns and CLEANMAS_ROW_ID in X_repaired.columns:
        dirty_by_id = X_dirty.drop_duplicates(subset=[CLEANMAS_ROW_ID], keep="first").set_index(
            CLEANMAS_ROW_ID,
            drop=False,
        )
        repaired_by_id = X_repaired.drop_duplicates(subset=[CLEANMAS_ROW_ID], keep="first").set_index(
            CLEANMAS_ROW_ID,
            drop=False,
        )
        common_ids = dirty_by_id.index.intersection(repaired_by_id.index)
        for row_id in common_ids:
            row_id_int = int(row_id)
            for col in common_cols:
                if not _same_value(dirty_by_id.at[row_id, col], repaired_by_id.at[row_id, col]):
                    changed_cells.add((row_id_int, col))
    else:
        n_rows = min(len(X_dirty), len(X_repaired))
        for row_id in range(n_rows):
            for col in common_cols:
                if not _same_value(X_dirty.at[row_id, col], X_repaired.at[row_id, col]):
                    changed_cells.add((row_id, col))

    true_positive = len(corrupted_cells & changed_cells)
    false_positive = len(changed_cells - corrupted_cells)
    false_negative = len(corrupted_cells - changed_cells)

    precision = true_positive / (true_positive + false_positive) if true_positive + false_positive else 0.0
    recall = true_positive / (true_positive + false_negative) if true_positive + false_negative else 0.0
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall
        else 0.0
    )

    exact_restored = 0
    changed_corrupted = corrupted_cells & changed_cells
    old_values = {
        (int(entry["row_id"]), str(entry["column"])): entry.get("old_value")
        for entry in corruption_log
        if entry.get("log_level") == "cell" and "row_id" in entry and "column" in entry
    }
    for row_id, col in changed_corrupted:
        if CLEANMAS_ROW_ID in X_repaired.columns:
            repaired_rows = X_repaired[X_repaired[CLEANMAS_ROW_ID] == row_id]
            if repaired_rows.empty or col not in repaired_rows.columns:
                continue
            repaired_value = repaired_rows.iloc[0][col]
        elif row_id < len(X_repaired) and col in X_repaired.columns:
            repaired_value = X_repaired.at[row_id, col]
        else:
            continue

        if _same_value(repaired_value, old_values.get((row_id, col))):
            exact_restored += 1

    exact_repair_accuracy = exact_restored / len(changed_corrupted) if changed_corrupted else 0.0

    duplicate_logs = [entry for entry in corruption_log if entry.get("error_type") == "duplicate_row"]
    duplicate_source_ids = {
        int(entry["source_row_id"])
        for entry in duplicate_logs
        if "source_row_id" in entry
    }
    if CLEANMAS_ROW_ID in X_dirty.columns and CLEANMAS_ROW_ID in X_repaired.columns:
        dirty_duplicate_extra_rows = int(X_dirty[CLEANMAS_ROW_ID].duplicated(keep="first").sum())
        repaired_duplicate_extra_rows = int(X_repaired[CLEANMAS_ROW_ID].duplicated(keep="first").sum())
    else:
        dirty_duplicate_extra_rows = 0
        repaired_duplicate_extra_rows = 0
    duplicate_rows_removed = max(0, dirty_duplicate_extra_rows - repaired_duplicate_extra_rows)
    duplicate_recall = (
        duplicate_rows_removed / len(duplicate_logs)
        if duplicate_logs
        else 0.0
    )

    return {
        "corrupted_cell_count": len(corrupted_cells),
        "changed_cell_count": len(changed_cells),
        "cell_repair_tp": true_positive,
        "cell_repair_fp": false_positive,
        "cell_repair_fn": false_negative,
        "cell_repair_precision": float(precision),
        "cell_repair_recall": float(recall),
        "cell_repair_f1": float(f1),
        "cell_exact_repair_accuracy": float(exact_repair_accuracy),
        "duplicate_row_corruption_count": len(duplicate_logs),
        "duplicate_source_row_count": len(duplicate_source_ids),
        "duplicate_extra_rows_before": dirty_duplicate_extra_rows,
        "duplicate_extra_rows_after": repaired_duplicate_extra_rows,
        "duplicate_rows_removed": duplicate_rows_removed,
        "duplicate_row_removal_recall": float(duplicate_recall),
    }


def compute_label_noise_flag_metrics(
    ledger: list[dict] | None,
    corruption_log: list[dict],
) -> dict:
    """Compute label-noise detection metrics separately from repair metrics."""
    noisy_label_positions = {
        int(entry["row_position"])
        for entry in corruption_log
        if entry.get("error_type") == "label_noise" and "row_position" in entry
    }
    flagged_positions: set[int] = set()
    for entry in ledger or []:
        candidate = entry.get("candidate") or {}
        if candidate.get("operation") != "flag_label_noise":
            continue
        operation_info = entry.get("operation_info") or {}
        for idx in operation_info.get("flagged_indices", []) or []:
            try:
                flagged_positions.add(int(idx))
            except Exception:
                continue

    true_positive = len(noisy_label_positions & flagged_positions)
    false_positive = len(flagged_positions - noisy_label_positions)
    false_negative = len(noisy_label_positions - flagged_positions)
    precision = true_positive / (true_positive + false_positive) if true_positive + false_positive else 0.0
    recall = true_positive / (true_positive + false_negative) if true_positive + false_negative else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "label_noise_count": len(noisy_label_positions),
        "flagged_label_count": len(flagged_positions),
        "label_noise_flag_tp": true_positive,
        "label_noise_flag_fp": false_positive,
        "label_noise_flag_fn": false_negative,
        "label_noise_flag_precision": float(precision),
        "label_noise_flag_recall": float(recall),
        "label_noise_flag_f1": float(f1),
    }
