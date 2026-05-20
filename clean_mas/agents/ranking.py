"""Candidate ranking for repair planners."""

from __future__ import annotations

from typing import Callable

import json
import pandas as pd

from clean_mas.operations.library import execute_repair_candidate
from clean_mas.verification.constraints import constraint_violation_count


RISK_PENALTY = {
    "low": 0.0,
    "medium": 0.05,
    "high": 0.15,
}

OPERATION_PRIOR = {
    "impute_missing": 0.08,
    "cap_outliers": 0.07,
    "remove_duplicates": 0.06,
    "standardize_category": 0.03,
    "flag_label_noise": 0.01,
}


def candidate_outcome_key(candidate: dict) -> str:
    payload = {
        "operation": candidate.get("operation"),
        "column": candidate.get("column"),
    }
    return json.dumps(payload, sort_keys=True, default=str)


def utility_lookup_key(candidate: dict) -> str:
    return f"{candidate.get('operation')}::{candidate.get('column')}"


def lookup_candidate_utility(candidate: dict, operation_utility: dict | None = None) -> float:
    if not operation_utility:
        return 0.0
    operation = str(candidate.get("operation"))
    column = candidate.get("column")
    keys = [
        f"{operation}::{column}",
        f"{operation}::*",
        f"*::{column}",
    ]
    for key in keys:
        if key in operation_utility:
            try:
                return float(operation_utility[key])
            except Exception:
                return 0.0
    return 0.0


def rank_repair_candidates(
    candidates: list[dict],
    X: pd.DataFrame,
    y: pd.Series,
    constraint_fn: Callable[[pd.DataFrame], dict[str, int]] | None = None,
    blocked_outcome_keys: set[str] | None = None,
    operation_utility: dict | None = None,
) -> list[dict]:
    """Rank candidates using cheap, non-downstream signals.

    The verifier remains the final authority. This ranker only decides which
    candidates should be tried first, using expected effect, edit cost,
    constraint reduction, risk, and repair-memory penalties.
    """
    blocked_outcome_keys = blocked_outcome_keys or set()
    before_constraints = (
        constraint_violation_count(constraint_fn(X)) if constraint_fn is not None else 0
    )
    ranked: list[dict] = []

    for candidate in candidates:
        enriched = dict(candidate)
        outcome_key = candidate_outcome_key(candidate)
        try:
            X_candidate, _y_candidate, op_info = execute_repair_candidate(X, y, candidate)
            after_constraints = (
                constraint_violation_count(constraint_fn(X_candidate))
                if constraint_fn is not None
                else before_constraints
            )
            constraint_reduction = max(0, before_constraints - after_constraints)
            edit_cost = float(op_info.get("weighted_edit_cost", 0.0))
            changed_units = (
                int(op_info.get("cell_edits", 0))
                + int(op_info.get("rows_dropped", 0))
                + int(op_info.get("label_changes", 0))
                + int(op_info.get("flagged_count", 0))
            )
            no_effect_penalty = 0.4 if changed_units == 0 else 0.0
            memory_penalty = 0.5 if outcome_key in blocked_outcome_keys else 0.0
            risk_penalty = RISK_PENALTY.get(str(candidate.get("risk", "medium")).lower(), 0.05)
            operation_prior = OPERATION_PRIOR.get(candidate.get("operation"), 0.0)
            utility_score = lookup_candidate_utility(candidate, operation_utility)
            score = (
                operation_prior
                + utility_score
                + 0.20 * float(constraint_reduction)
                + min(0.15, edit_cost * 2.0)
                - edit_cost
                - risk_penalty
                - no_effect_penalty
                - memory_penalty
            )
            enriched["ranking"] = {
                "score": float(score),
                "constraint_reduction": int(constraint_reduction),
                "weighted_edit_cost": edit_cost,
                "changed_units": int(changed_units),
                "risk_penalty": float(risk_penalty),
                "memory_penalty": float(memory_penalty),
                "no_effect_penalty": float(no_effect_penalty),
                "utility_score": float(utility_score),
                "utility_key": utility_lookup_key(candidate),
            }
        except Exception as exc:
            enriched["ranking"] = {
                "score": -999.0,
                "error": str(exc),
                "memory_penalty": float(0.5 if outcome_key in blocked_outcome_keys else 0.0),
            }
        ranked.append(enriched)

    ranked.sort(key=lambda item: item.get("ranking", {}).get("score", -999.0), reverse=True)
    return ranked
