"""CLEAN-MAS V1 orchestration loop."""

from __future__ import annotations

from typing import Callable

import pandas as pd

from clean_mas.agents.planners import deterministic_repair_planner, harmful_repair_candidate
from clean_mas.agents.profiling import profile_dataset
from clean_mas.operations.library import execute_repair_candidate
from clean_mas.verification.ledger import create_ledger_entry
from clean_mas.verification.verifier import accept_repair, verifier_evaluate


def run_clean_mas(
    X_dirty: pd.DataFrame,
    y_dirty: pd.Series,
    X_validation: pd.DataFrame,
    y_validation: pd.Series,
    constraint_fn: Callable[[pd.DataFrame], dict[str, int]],
    planner_fn: Callable[[dict, pd.DataFrame], list[dict]] | None = None,
    max_repairs: int = 8,
    model_type: str = "logreg",
    include_harmful_test: bool = True,
    use_downstream_objective: bool = True,
) -> tuple[pd.DataFrame, pd.Series, list[dict]]:
    X_current = X_dirty.reset_index(drop=True).copy()
    y_current = y_dirty.reset_index(drop=True).copy()
    ledger: list[dict] = []
    planner_fn = planner_fn or deterministic_repair_planner

    if include_harmful_test:
        candidate = harmful_repair_candidate(X_current)
        try:
            X_candidate, y_candidate, op_info = execute_repair_candidate(X_current, y_current, candidate)
            verification = verifier_evaluate(
                X_current,
                y_current,
                X_candidate,
                y_candidate,
                X_validation,
                y_validation,
                constraint_fn,
                op_info,
                model_type=model_type,
            )
            decision, reasons, warnings = accept_repair(
                verification,
                reject_intentionally_harmful=use_downstream_objective,
                use_downstream_objective=use_downstream_objective,
            )
            ledger.append(
                create_ledger_entry(
                    "R-harmful-000",
                    candidate,
                    op_info,
                    verification,
                    decision,
                    reasons,
                    warnings,
                    agent_name="VerifierTest",
                )
            )
            if decision == "accept":
                X_current = X_candidate.reset_index(drop=True).copy()
                y_current = y_candidate.reset_index(drop=True).copy()
        except Exception as exc:
            ledger.append(
                create_ledger_entry(
                    "R-harmful-000",
                    candidate,
                    None,
                    None,
                    "error",
                    error=str(exc),
                    agent_name="VerifierTest",
                )
            )

    for step in range(max_repairs):
        profile = profile_dataset(X_current)
        candidates = planner_fn(profile, X_current)
        if not candidates:
            break

        accepted_any = False
        for idx, candidate in enumerate(candidates):
            repair_id = f"R-{step:03d}-{idx:03d}"
            try:
                X_candidate, y_candidate, op_info = execute_repair_candidate(
                    X_current,
                    y_current,
                    candidate,
                )
                verification = verifier_evaluate(
                    X_current,
                    y_current,
                    X_candidate,
                    y_candidate,
                    X_validation,
                    y_validation,
                    constraint_fn,
                    op_info,
                    model_type=model_type,
                )
                decision, reasons, warnings = accept_repair(
                    verification,
                    use_downstream_objective=use_downstream_objective,
                )
                ledger.append(
                    create_ledger_entry(
                        repair_id,
                        candidate,
                        op_info,
                        verification,
                        decision,
                        reasons,
                        warnings,
                    )
                )
                if decision == "accept":
                    X_current = X_candidate.reset_index(drop=True).copy()
                    y_current = y_candidate.reset_index(drop=True).copy()
                    accepted_any = True
                    break
            except Exception as exc:
                ledger.append(
                    create_ledger_entry(
                        repair_id,
                        candidate,
                        None,
                        None,
                        "error",
                        error=str(exc),
                    )
                )

        if not accepted_any:
            break

    return X_current, y_current, ledger


def run_without_verifier(
    X_dirty: pd.DataFrame,
    y_dirty: pd.Series,
    max_repairs: int = 8,
    planner_fn: Callable[[dict, pd.DataFrame], list[dict]] | None = None,
) -> tuple[pd.DataFrame, pd.Series, list[dict]]:
    X_current = X_dirty.reset_index(drop=True).copy()
    y_current = y_dirty.reset_index(drop=True).copy()
    ledger: list[dict] = []
    planner_fn = planner_fn or deterministic_repair_planner

    for step in range(max_repairs):
        candidates = planner_fn(profile_dataset(X_current), X_current)
        if not candidates:
            break
        candidate = candidates[0]
        try:
            X_current, y_current, op_info = execute_repair_candidate(X_current, y_current, candidate)
            ledger.append(
                create_ledger_entry(
                    f"NV-{step:03d}",
                    candidate,
                    op_info,
                    None,
                    "accepted_without_verifier",
                    agent_name="NoVerifier",
                )
            )
        except Exception as exc:
            ledger.append(
                create_ledger_entry(
                    f"NV-{step:03d}",
                    candidate,
                    None,
                    None,
                    "error",
                    error=str(exc),
                    agent_name="NoVerifier",
                )
            )
            break
    return X_current.reset_index(drop=True), y_current.reset_index(drop=True), ledger


def run_single_agent_without_verifier(
    X_dirty: pd.DataFrame,
    y_dirty: pd.Series,
    planner_fn: Callable[[dict, pd.DataFrame], list[dict]] | None = None,
) -> tuple[pd.DataFrame, pd.Series, list[dict]]:
    """Apply only the first proposed repair without verification.

    This is the V1 stand-in for a Single LLM Agent baseline. When an actual
    LLM planner is connected, pass it through planner_fn.
    """
    X_current = X_dirty.reset_index(drop=True).copy()
    y_current = y_dirty.reset_index(drop=True).copy()
    planner_fn = planner_fn or deterministic_repair_planner
    candidates = planner_fn(profile_dataset(X_current), X_current)
    if not candidates:
        return X_current, y_current, []

    candidate = candidates[0]
    try:
        X_after, y_after, op_info = execute_repair_candidate(X_current, y_current, candidate)
        ledger = [
            create_ledger_entry(
                "SA-000",
                candidate,
                op_info,
                None,
                "applied_without_verifier",
                agent_name="SingleAgent",
            )
        ]
        return X_after.reset_index(drop=True), y_after.reset_index(drop=True), ledger
    except Exception as exc:
        ledger = [
            create_ledger_entry(
                "SA-000",
                candidate,
                None,
                None,
                "error",
                error=str(exc),
                agent_name="SingleAgent",
            )
        ]
        return X_current, y_current, ledger
