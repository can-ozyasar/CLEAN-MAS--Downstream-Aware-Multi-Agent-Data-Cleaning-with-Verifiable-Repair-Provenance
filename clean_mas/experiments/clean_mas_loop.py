"""CLEAN-MAS V1 orchestration loop."""

from __future__ import annotations

import json
from typing import Callable

import pandas as pd

from clean_mas.agents.planners import deterministic_repair_planner, harmful_repair_candidate
from clean_mas.agents.profiling import profile_dataset
from clean_mas.agents.quality import inspect_data_quality
from clean_mas.agents.ranking import rank_repair_candidates
from clean_mas.operations.library import execute_repair_candidate
from clean_mas.verification.ledger import create_ledger_entry
from clean_mas.verification.pilot import pilot_verifier_evaluate, requires_pilot_verification
from clean_mas.verification.verifier import accept_repair, verifier_evaluate


def candidate_signature(candidate: dict) -> str:
    """Stable signature for repeat-suppression within one run."""
    payload = {
        "operation": candidate.get("operation"),
        "column": candidate.get("column"),
        "parameters": candidate.get("parameters") or {},
    }
    return json.dumps(payload, sort_keys=True, default=str)


def candidate_outcome_key(candidate: dict) -> str:
    """Broader key used by repair memory to avoid repeating the same action."""
    payload = {
        "operation": candidate.get("operation"),
        "column": candidate.get("column"),
    }
    return json.dumps(payload, sort_keys=True, default=str)


def build_repair_memory(ledger: list[dict], blocked_outcome_keys: set[str] | None = None) -> dict:
    """Summarize previous repair outcomes for the next planner call."""
    memory = {
        "accepted": [],
        "rejected": [],
        "no_op": [],
        "errors": [],
        "blocked_operation_columns": sorted(blocked_outcome_keys or []),
        "instructions": [
            "Do not repeat candidates listed in rejected, no_op, errors, or blocked_operation_columns.",
            "Do not propose impute_missing for columns already accepted or no-op for impute_missing.",
            "Prefer a different operation/column pair when a previous candidate had no effect.",
        ],
    }
    buckets = {
        "accept": "accepted",
        "accepted_without_verifier": "accepted",
        "applied_without_verifier": "accepted",
        "reject": "rejected",
        "no_op": "no_op",
        "error": "errors",
    }
    for entry in ledger[-20:]:
        candidate = entry.get("candidate") or {}
        decision = entry.get("decision")
        bucket = buckets.get(decision)
        if not bucket:
            continue
        verification = entry.get("verification") or {}
        operation_info = entry.get("operation_info") or {}
        memory[bucket].append(
            {
                "operation": candidate.get("operation"),
                "column": candidate.get("column"),
                "parameters": candidate.get("parameters") or {},
                "decision": decision,
                "reasons": entry.get("reasons") or [],
                "delta_macro_f1": verification.get("delta_macro_f1"),
                "cell_edits": operation_info.get("cell_edits"),
                "rows_dropped": operation_info.get("rows_dropped"),
                "weighted_edit_cost": operation_info.get("weighted_edit_cost"),
            }
        )
    return memory


def build_operation_utility_from_ledger(
    ledger: list[dict],
    base_utility: dict | None = None,
) -> dict:
    utility = dict(base_utility or {})
    for entry in ledger:
        candidate = entry.get("candidate") or {}
        operation = candidate.get("operation")
        column = candidate.get("column")
        if not operation:
            continue
        key = f"{operation}::{column}"
        verification = entry.get("verification") or {}
        delta = verification.get("delta_macro_f1")
        if delta is None:
            continue
        try:
            value = float(delta)
        except Exception:
            continue
        if entry.get("decision") == "reject":
            value -= 0.03
        elif entry.get("decision") == "accept":
            value += 0.01
        utility[key] = max(-0.20, min(0.20, float(utility.get(key, 0.0)) + value))
    return utility


def profile_with_repair_memory(profile: dict, ledger: list[dict], blocked_outcome_keys: set[str]) -> dict:
    enriched = dict(profile)
    enriched["repair_memory"] = build_repair_memory(ledger, blocked_outcome_keys)
    return enriched


def maybe_profile_with_memory(
    profile: dict,
    ledger: list[dict],
    blocked_outcome_keys: set[str],
    use_repair_memory: bool,
) -> dict:
    if not use_repair_memory:
        return profile
    return profile_with_repair_memory(profile, ledger, blocked_outcome_keys)


def maybe_profile_with_quality_inspection(
    profile: dict,
    X: pd.DataFrame,
    use_quality_inspector: bool,
) -> dict:
    if not use_quality_inspector:
        return profile
    enriched = dict(profile)
    enriched["quality_inspection"] = inspect_data_quality(X)
    return enriched


def build_planner_profile(
    X: pd.DataFrame,
    ledger: list[dict],
    blocked_outcome_keys: set[str],
    use_repair_memory: bool,
    use_quality_inspector: bool,
    operation_utility: dict | None = None,
) -> dict:
    profile = profile_dataset(X)
    profile = maybe_profile_with_quality_inspection(profile, X, use_quality_inspector)
    profile = maybe_profile_with_memory(profile, ledger, blocked_outcome_keys, use_repair_memory)
    if operation_utility:
        enriched = dict(profile)
        enriched["operation_utility"] = operation_utility
        return enriched
    return profile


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
    use_repair_memory: bool = True,
    rank_candidates: bool = False,
    use_quality_inspector: bool = True,
    operation_utility: dict | None = None,
    use_pilot_verifier: bool = False,
) -> tuple[pd.DataFrame, pd.Series, list[dict]]:
    X_current = X_dirty.reset_index(drop=True).copy()
    y_current = y_dirty.reset_index(drop=True).copy()
    ledger: list[dict] = []
    planner_fn = planner_fn or deterministic_repair_planner
    blocked_signatures: set[str] = set()
    blocked_outcome_keys: set[str] = set()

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
        current_operation_utility = (
            build_operation_utility_from_ledger(ledger, operation_utility)
            if operation_utility is not None
            else None
        )
        profile = build_planner_profile(
            X_current,
            ledger,
            blocked_outcome_keys,
            use_repair_memory,
            use_quality_inspector,
            current_operation_utility,
        )
        candidates = planner_fn(profile, X_current)
        if rank_candidates:
            candidates = rank_repair_candidates(
                candidates,
                X_current,
                y_current,
                constraint_fn=constraint_fn,
                blocked_outcome_keys=blocked_outcome_keys,
                operation_utility=current_operation_utility,
            )
        if not candidates:
            break

        accepted_any = False
        attempted_any = False
        for idx, candidate in enumerate(candidates):
            signature = candidate_signature(candidate)
            outcome_key = candidate_outcome_key(candidate)
            if signature in blocked_signatures or (
                use_repair_memory and outcome_key in blocked_outcome_keys
            ):
                continue
            attempted_any = True
            repair_id = f"R-{step:03d}-{idx:03d}"
            try:
                X_candidate, y_candidate, op_info = execute_repair_candidate(
                    X_current,
                    y_current,
                    candidate,
                )
                if use_pilot_verifier and use_downstream_objective and requires_pilot_verification(candidate, op_info):
                    pilot_verification = pilot_verifier_evaluate(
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
                    pilot_decision, pilot_reasons, pilot_warnings = accept_repair(
                        pilot_verification,
                        min_macro_f1_delta=-0.001,
                        use_downstream_objective=True,
                    )
                    if pilot_decision == "reject":
                        blocked_signatures.add(signature)
                        if use_repair_memory:
                            blocked_outcome_keys.add(outcome_key)
                        ledger.append(
                            create_ledger_entry(
                                repair_id,
                                candidate,
                                op_info,
                                pilot_verification,
                                "reject",
                                ["pilot_verifier_rejected"] + pilot_reasons,
                                pilot_warnings,
                            )
                        )
                        continue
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
                    if use_repair_memory:
                        blocked_outcome_keys.add(outcome_key)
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
                    if use_repair_memory:
                        blocked_outcome_keys.add(outcome_key)
                    accepted_any = True
                    break
                if decision == "reject":
                    blocked_signatures.add(signature)
                    if use_repair_memory:
                        blocked_outcome_keys.add(outcome_key)
            except Exception as exc:
                blocked_signatures.add(signature)
                if use_repair_memory:
                    blocked_outcome_keys.add(outcome_key)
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
    use_repair_memory: bool = True,
    rank_candidates: bool = False,
    use_quality_inspector: bool = True,
    operation_utility: dict | None = None,
) -> tuple[pd.DataFrame, pd.Series, list[dict]]:
    X_current = X_dirty.reset_index(drop=True).copy()
    y_current = y_dirty.reset_index(drop=True).copy()
    ledger: list[dict] = []
    planner_fn = planner_fn or deterministic_repair_planner
    blocked_signatures: set[str] = set()
    blocked_outcome_keys: set[str] = set()

    for step in range(max_repairs):
        profile = build_planner_profile(
            X_current,
            ledger,
            blocked_outcome_keys,
            use_repair_memory,
            use_quality_inspector,
            operation_utility,
        )
        candidates = planner_fn(profile, X_current)
        if rank_candidates:
            candidates = rank_repair_candidates(
                candidates,
                X_current,
                y_current,
                constraint_fn=None,
                blocked_outcome_keys=blocked_outcome_keys,
                operation_utility=operation_utility,
            )
        if not candidates:
            break
        candidate = None
        signature = None
        outcome_key = None
        for cand in candidates:
            cand_signature = candidate_signature(cand)
            cand_outcome_key = candidate_outcome_key(cand)
            if cand_signature not in blocked_signatures and (
                not use_repair_memory or cand_outcome_key not in blocked_outcome_keys
            ):
                candidate = cand
                signature = cand_signature
                outcome_key = cand_outcome_key
                break
        if candidate is None or signature is None or outcome_key is None:
            break
        try:
            X_candidate, y_candidate, op_info = execute_repair_candidate(X_current, y_current, candidate)
            if is_no_op_operation(op_info):
                blocked_signatures.add(signature)
                if use_repair_memory:
                    blocked_outcome_keys.add(outcome_key)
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
            if use_repair_memory:
                blocked_outcome_keys.add(outcome_key)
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
            if use_repair_memory:
                blocked_outcome_keys.add(outcome_key)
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
    use_repair_memory: bool = True,
    rank_candidates: bool = False,
    use_quality_inspector: bool = True,
    operation_utility: dict | None = None,
) -> tuple[pd.DataFrame, pd.Series, list[dict]]:
    """Apply only the first proposed repair without verification.

    This is the V1 stand-in for a Single LLM Agent baseline. When an actual
    LLM planner is connected, pass it through planner_fn.
    """
    X_current = X_dirty.reset_index(drop=True).copy()
    y_current = y_dirty.reset_index(drop=True).copy()
    planner_fn = planner_fn or deterministic_repair_planner
    candidates = planner_fn(
        build_planner_profile(X_current, [], set(), use_repair_memory, use_quality_inspector, operation_utility),
        X_current,
    )
    if rank_candidates:
        candidates = rank_repair_candidates(candidates, X_current, y_current, operation_utility=operation_utility)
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
