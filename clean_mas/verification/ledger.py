"""Repair ledger helpers."""

from __future__ import annotations

import time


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
    attempts = [entry for entry in ledger if entry.get("decision") in {"accept", "reject", "error"}]
    if not attempts:
        return 0.0
    invalid = [entry for entry in attempts if entry.get("decision") in {"reject", "error"}]
    return float(len(invalid) / len(attempts))


def rollback_rate(ledger: list[dict]) -> float:
    attempts = [entry for entry in ledger if entry.get("decision") in {"accept", "reject"}]
    if not attempts:
        return 0.0
    rejects = [entry for entry in attempts if entry.get("decision") == "reject"]
    return float(len(rejects) / len(attempts))

