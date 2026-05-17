"""Repair quality metrics based on cell-level corruption logs."""

from __future__ import annotations

from typing import Any

import pandas as pd


def _same_value(left: Any, right: Any) -> bool:
    if pd.isna(left) and pd.isna(right):
        return True
    return left == right


def compute_cell_intervention_metrics(
    X_dirty: pd.DataFrame,
    X_repaired: pd.DataFrame,
    corruption_log: list[dict],
) -> dict:
    """Compute V1.1 cell-level repair/intervention metrics.

    This metric asks whether the system changed cells that were actually
    corrupted. It intentionally excludes row-level duplicate logs.

    Notes:
    - Duplicate removal is a row-level operation and is not counted here.
    - Exact value restoration is reported separately because imputation may
      make a useful repair without recovering the original hidden value.
    """
    corrupted_cells = {
        (int(entry["row_id"]), entry["column"])
        for entry in corruption_log
        if entry.get("log_level") == "cell" and "row_id" in entry and "column" in entry
    }

    n_rows = min(len(X_dirty), len(X_repaired))
    common_cols = [col for col in X_dirty.columns if col in X_repaired.columns]
    changed_cells: set[tuple[int, str]] = set()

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
        (int(entry["row_id"]), entry["column"]): entry.get("old_value")
        for entry in corruption_log
        if entry.get("log_level") == "cell" and "row_id" in entry and "column" in entry
    }
    for row_id, col in changed_corrupted:
        if row_id < len(X_repaired) and col in X_repaired.columns:
            if _same_value(X_repaired.at[row_id, col], old_values.get((row_id, col))):
                exact_restored += 1

    exact_repair_accuracy = exact_restored / len(changed_corrupted) if changed_corrupted else 0.0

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
    }

