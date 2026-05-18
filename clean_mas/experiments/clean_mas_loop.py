"""CLEAN-MAS V1 orchestration loop."""

from __future__ import annotations

import json
from typing import Callable

import pandas as pd

from clean_mas.agents.planners import deterministic_repair_planner, harmful_repair_candidate
from clean_mas.agents.profiling import profile_dataset
from clean_mas.operations.library import execute_repair_candidate
from clean_mas.verification.ledger import create_ledger_entry
from clean_mas.verification.verifier import accept_repair, verifier_evaluate


def candidate_signature(candidate: dict) -> str:
    """Stable signature for repeat-suppression within one run."""
    payload = {
        "operation": candidate.get("operation"),
        "column": candidate.get("column"),
        "parameters": candidate.get("parameters") or {},
    }
    return json.dumps(payload, sort_keys=True, default=str)


def is_no_op_operation(operation_info: dict | None) -> bool:
    if not operation_info:
        return False
    return (
        int(operation_info.get("cell_edits", 0)) == 0
        and int(operation_info.get("rows_dropped", 0)) == 0
        and int(operation_info.get("label_changes", 0)) == 0
        and int(operation_info.get("flagged_count", 0)) == 0
    )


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
    blocked_signatures: set[str] = set()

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
        attempted_any = False
        for idx, candidate in enumerate(candidates):
            signature = candidate_signature(candidate)
            if signature in blocked_signatures:
                continue
            attempted_any = True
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
                if decision == "accept" and is_no_op_operation(op_info):
                    decision = "no_op"
                    reasons = ["no_effect_on_dataset"]
                    blocked_signatures.add(signature)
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
                if decision == "reject":
                    blocked_signatures.add(signature)
            except Exception as exc:
                blocked_signatures.add(signature)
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

        if not accepted_any or not attempted_any:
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
    blocked_signatures: set[str] = set()

    for step in range(max_repairs):
        candidates = planner_fn(profile_dataset(X_current), X_current)
        if not candidates:
            break
        candidate = None
        signature = None
        for cand in candidates:
            cand_signature = candidate_signature(cand)
            if cand_signature not in blocked_signatures:
                candidate = cand
                signature = cand_signature
                break
        if candidate is None or signature is None:
            break
        try:
            X_candidate, y_candidate, op_info = execute_repair_candidate(X_current, y_current, candidate)
            if is_no_op_operation(op_info):
                blocked_signatures.add(signature)
                ledger.append(
                    create_ledger_entry(
                        f"NV-{step:03d}",
                        candidate,
                        op_info,
                        None,
                        "no_op",
                        reasons=["no_effect_on_dataset"],
                        agent_name="NoVerifier",
                    )
                )
                continue
            X_current = X_candidate.reset_index(drop=True).copy()
            y_current = y_candidate.reset_index(drop=True).copy()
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
            blocked_signatures.add(signature)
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
        decision = "no_op" if is_no_op_operation(op_info) else "applied_without_verifier"
        reasons = ["no_effect_on_dataset"] if decision == "no_op" else []
        ledger = [
            create_ledger_entry(
                "SA-000",
                candidate,
                op_info,
                None,
                decision,
                reasons=reasons,
                agent_name="SingleAgent",
            )
        ]
        if decision == "no_op":
            return X_current, y_current, ledger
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
