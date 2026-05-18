"""Repair ledger helpers."""

from __future__ import annotations

import time

APPLIED_DECISIONS = {"accept", "accepted_without_verifier", "applied_without_verifier"}
NO_OP_DECISIONS = {"no_op"}
ATTEMPT_DECISIONS = APPLIED_DECISIONS | NO_OP_DECISIONS | {"reject", "error"}


def create_ledger_entry(
    repair_id: str,
    candidate: dict,
    operation_info: dict | None,
    verification: dict | None,
    decision: str,
    reasons: list[str] | None = None,
    warnings: list[str] | None = None,
    agent_name: str = "CLEAN-MAS",
    error: str | None = None,
) -> dict:
    return {
        "repair_id": repair_id,
        "timestamp": time.time(),
        "agent_name": agent_name,
        "candidate": candidate,
        "operation_info": operation_info,
        "verification": verification,
        "decision": decision,
        "reasons": reasons or [],
        "warnings": warnings or [],
        "error": error,
    }


def invalid_repair_rate(ledger: list[dict]) -> float:
    attempts = [entry for entry in ledger if entry.get("decision") in ATTEMPT_DECISIONS]
    if not attempts:
        return 0.0
    invalid = [entry for entry in attempts if entry.get("decision") in {"reject", "error"}]
    return float(len(invalid) / len(attempts))


def rollback_rate(ledger: list[dict]) -> float:
    attempts = [entry for entry in ledger if entry.get("decision") in ATTEMPT_DECISIONS - {"error"}]
    if not attempts:
        return 0.0
    rejects = [entry for entry in attempts if entry.get("decision") == "reject"]
    return float(len(rejects) / len(attempts))


def summarize_repair_attempts(ledger: list[dict]) -> dict:
    applied = [entry for entry in ledger if entry.get("decision") in APPLIED_DECISIONS]
    no_ops = [entry for entry in ledger if entry.get("decision") in NO_OP_DECISIONS]
    rejected = [entry for entry in ledger if entry.get("decision") == "reject"]
    errors = [entry for entry in ledger if entry.get("decision") == "error"]
    attempts = [entry for entry in ledger if entry.get("decision") in ATTEMPT_DECISIONS]

    def costs(entries: list[dict]) -> list[float]:
        return [
            float((entry.get("operation_info") or {}).get("weighted_edit_cost", 0.0))
            for entry in entries
            if entry.get("operation_info")
        ]

    attempted_costs = costs(attempts)
    applied_costs = costs(applied)
    rejected_costs = costs(rejected)

    return {
        "applied_repairs": len(applied),
        "accepted_repairs": len(applied),
        "rejected_repairs": len(rejected),
        "no_op_repairs": len(no_ops),
        "error_repairs": len(errors),
        "attempted_repairs": len(attempts),
        "invalid_repair_rate": invalid_repair_rate(ledger),
        "rollback_rate": rollback_rate(ledger),
        "attempted_weighted_edit_cost_mean": (
            float(sum(attempted_costs) / len(attempted_costs)) if attempted_costs else 0.0
        ),
        "applied_weighted_edit_cost_mean": (
            float(sum(applied_costs) / len(applied_costs)) if applied_costs else 0.0
        ),
        "rejected_weighted_edit_cost_mean": (
            float(sum(rejected_costs) / len(rejected_costs)) if rejected_costs else 0.0
        ),
    }
