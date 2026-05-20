"""Verifier-guided acceptance checks."""

from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd

from clean_mas.evaluation.modeling import evaluate_model
from clean_mas.verification.constraints import constraint_violation_count


def verifier_evaluate(
    X_before: pd.DataFrame,
    y_before: pd.Series,
    X_after: pd.DataFrame,
    y_after: pd.Series,
    X_validation: pd.DataFrame,
    y_validation: pd.Series,
    constraint_fn: Callable[[pd.DataFrame], dict[str, int]],
    operation_info: dict,
    model_type: str = "logreg",
) -> dict:
    before_metrics = evaluate_model(
        X_before, y_before, X_validation, y_validation, model_type=model_type
    )
    after_metrics = evaluate_model(
        X_after, y_after, X_validation, y_validation, model_type=model_type
    )
    before_constraints = constraint_fn(X_before)
    after_constraints = constraint_fn(X_after)
    before_v = constraint_violation_count(before_constraints)
    after_v = constraint_violation_count(after_constraints)

    return {
        "before_metrics": before_metrics,
        "after_metrics": after_metrics,
        "delta_macro_f1": float(after_metrics["macro_f1"] - before_metrics["macro_f1"]),
        "delta_roc_auc": float(after_metrics.get("roc_auc", np.nan) - before_metrics.get("roc_auc", np.nan)),
        "constraint_violations_before": before_v,
        "constraint_violations_after": after_v,
        "delta_constraint_reduction": int(before_v - after_v),
        "operation_info": operation_info,
    }


def accept_repair(
    verification: dict,
    min_macro_f1_delta: float = -0.002,
    max_weighted_edit_cost: float = 0.15,
    max_row_drop_rate: float = 0.10,
    reject_intentionally_harmful: bool = False,
    use_downstream_objective: bool = True,
) -> tuple[str, list[str], list[str]]:
    """Return decision, hard failure reasons, soft warnings."""
    reasons: list[str] = []
    warnings: list[str] = []
    op_info = verification.get("operation_info", {})
    delta_macro_f1 = float(verification.get("delta_macro_f1", 0.0))
    weighted_edit_cost = float(op_info.get("weighted_edit_cost", 0.0))
    row_drop_rate = float(op_info.get("row_drop_rate", 0.0))
    rows_dropped = int(op_info.get("rows_dropped", 0))

    if reject_intentionally_harmful and op_info.get("intentionally_harmful"):
        reasons.append("intentionally_harmful_candidate")

    if use_downstream_objective and delta_macro_f1 < min_macro_f1_delta:
        reasons.append("validation_macro_f1_decreased_too_much")

    if verification["constraint_violations_after"] > verification["constraint_violations_before"]:
        reasons.append("constraint_violations_increased")

    if weighted_edit_cost > max_weighted_edit_cost:
        reasons.append("weighted_edit_cost_too_high")

    if row_drop_rate > max_row_drop_rate:
        reasons.append("row_drop_rate_too_high")

    if use_downstream_objective and rows_dropped > 0:
        if weighted_edit_cost >= 0.10 and delta_macro_f1 < 0.015:
            reasons.append("row_drop_validation_gain_too_small_for_high_cost")
        elif row_drop_rate >= 0.02 and delta_macro_f1 < 0.01:
            reasons.append("row_drop_validation_gain_too_small")

    if op_info.get("cell_edit_rate", 0.0) > 0.05:
        warnings.append("high_cell_edit_rate")

    if rows_dropped > 0 and weighted_edit_cost >= 0.10:
        warnings.append("high_row_drop_edit_cost")

    if reasons:
        return "reject", reasons, warnings
    return "accept", reasons, warnings
