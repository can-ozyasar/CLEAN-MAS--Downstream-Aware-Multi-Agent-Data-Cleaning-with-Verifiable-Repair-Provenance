"""Repair planners for CLEAN-MAS."""

from __future__ import annotations

import json
from typing import Callable

import pandas as pd

from clean_mas.config import ALLOWED_OPERATIONS
from clean_mas.utils.metadata import feature_columns


def suggest_case_normalization_mapping(X: pd.DataFrame, column: str) -> dict[str, str]:
    values = X[column].dropna().astype(str).unique()
    groups: dict[str, list[str]] = {}
    for value in values:
        groups.setdefault(value.lower().strip(), []).append(value)

    mapping: dict[str, str] = {}
    for variants in groups.values():
        if len(variants) <= 1:
            continue
        canonical = max(variants, key=lambda v: int((X[column].astype(str) == v).sum()))
        for value in variants:
            if value != canonical:
                mapping[value] = canonical
    return mapping


def deterministic_repair_planner(profile: dict, X: pd.DataFrame | None = None) -> list[dict]:
    candidates: list[dict] = []
    for col, info in profile["columns"].items():
        dtype = info.get("dtype", "")
        if info.get("missing_rate", 0.0) > 0:
            strategy = "median" if any(x in dtype for x in ["int", "float"]) else "most_frequent"
            candidates.append(
                {
                    "operation": "impute_missing",
                    "column": col,
                    "parameters": {"strategy": strategy},
                    "risk": "low",
                    "reason": "missing values detected",
                }
            )

        if any(x in dtype for x in ["int", "float"]):
            q1 = info.get("q1")
            q3 = info.get("q3")
            max_value = info.get("max")
            min_value = info.get("min")
            if q1 is not None and q3 is not None and max_value is not None and min_value is not None:
                iqr = q3 - q1
                if iqr > 0 and (max_value > q3 + 5 * iqr or min_value < q1 - 5 * iqr):
                    candidates.append(
                        {
                            "operation": "cap_outliers",
                            "column": col,
                            "parameters": {"factor": 3.0},
                            "risk": "medium",
                            "reason": "extreme numeric outliers detected",
                        }
                    )

        if X is not None and X[col].dtype == object:
            mapping = suggest_case_normalization_mapping(X, col)
            if mapping:
                candidates.append(
                    {
                        "operation": "standardize_category",
                        "column": col,
                        "parameters": {"mapping": mapping},
                        "risk": "low",
                        "reason": "case variants detected",
                    }
                )

    candidates.append(
        {
            "operation": "remove_duplicates",
            "column": None,
            "parameters": {},
            "risk": "low",
            "reason": "check exact duplicates",
        }
    )
    return candidates[:8]


def sanitize_repair_candidates(
    candidates: list[dict],
    X: pd.DataFrame,
    max_candidates: int = 8,
) -> list[dict]:
    """Validate and complete planner candidates before execution.

    This keeps LLM output inside the closed operation library.
    """
    sanitized: list[dict] = []
    feature_cols = set(feature_columns(X))
    for raw in candidates:
        if not isinstance(raw, dict):
            continue
        operation = raw.get("operation")
        if operation not in ALLOWED_OPERATIONS:
            continue
        column = raw.get("column")
        params = raw.get("parameters") or {}
        if not isinstance(params, dict):
            params = {}

        if operation != "remove_duplicates":
            if column not in feature_cols:
                continue
        else:
            column = None

        if operation == "impute_missing":
            dtype = str(X[column].dtype)
            default_strategy = "median" if any(x in dtype for x in ["int", "float"]) else "most_frequent"
            strategy = params.get("strategy", default_strategy)
            if strategy not in {"most_frequent", "median", "mean"}:
                strategy = default_strategy
            params = {"strategy": strategy}

        if operation == "standardize_category":
            mapping = params.get("mapping")
            if not isinstance(mapping, dict) or not mapping:
                mapping = suggest_case_normalization_mapping(X, column)
            if not mapping:
                continue
            params = {"mapping": mapping}

        if operation == "cap_outliers":
            try:
                factor = float(params.get("factor", 3.0))
            except Exception:
                factor = 3.0
            params = {"factor": factor}

        if operation == "flag_label_noise":
            indices = params.get("suspicious_indices", [])
            if not isinstance(indices, list):
                indices = []
            params = {"suspicious_indices": indices}

        sanitized.append(
            {
                "operation": operation,
                "column": column,
                "parameters": params,
                "risk": raw.get("risk", "medium"),
                "reason": raw.get("reason", "planner candidate"),
            }
        )
        if len(sanitized) >= max_candidates:
            break
    return sanitized


def harmful_repair_candidate(X: pd.DataFrame) -> dict:
    feature_cols = feature_columns(X)
    numeric_cols = X[feature_cols].select_dtypes(include=["number"]).columns.tolist()
    column = "age" if "age" in feature_cols else numeric_cols[0]
    return {
        "operation": "harmful_collapse_numeric_to_median",
        "column": column,
        "parameters": {},
        "risk": "high",
        "reason": "intentional harmful verifier rejection test",
    }


def build_repair_planner_prompt(profile_report: dict, allowed_operations: list[str] | None = None) -> str:
    allowed_operations = allowed_operations or ALLOWED_OPERATIONS
    compact_profile = {
        "n_rows": profile_report["n_rows"],
        "n_columns": profile_report["n_columns"],
        "columns": profile_report["columns"],
    }
    return f"""
You are a strict JSON-producing data cleaning repair planner.

Allowed operations:
{allowed_operations}

Return ONLY valid JSON with this schema:
{{
  "repair_candidates": [
    {{
      "operation": "one allowed operation",
      "column": "column name or null",
      "parameters": {{}},
      "risk": "low|medium|high",
      "reason": "short reason"
    }}
  ]
}}

Use only these exact operation names:
- impute_missing: column must be one existing column; parameters must be {{"strategy": "median"|"mean"|"most_frequent"}}
- cap_outliers: column must be numeric; parameters must be {{"factor": 3.0}}
- standardize_category: column must be categorical; parameters may be {{"mapping": {{}}}}
- remove_duplicates: column must be null; parameters must be {{}}
- flag_label_noise: parameters must be {{"suspicious_indices": []}}

Do not invent operation names. Do not include Markdown. Do not include explanations outside JSON.

Dataset profile:
{json.dumps(compact_profile, default=str)[:12000]}
""".strip()


def parse_json_safely(text: str) -> dict:
    try:
        start = text.find("{")
        end = text.rfind("}") + 1
        if start < 0 or end <= start:
            raise ValueError("No JSON object found")
        return json.loads(text[start:end])
    except Exception as exc:
        salvaged = _salvage_repair_candidates(text)
        if salvaged:
            return {"repair_candidates": salvaged, "parse_warning": str(exc)}
        return {"parse_error": str(exc), "raw": text}


def _salvage_repair_candidates(text: str) -> list[dict]:
    """Recover complete candidate objects from a truncated LLM JSON array."""
    marker = '"repair_candidates"'
    marker_pos = text.find(marker)
    if marker_pos < 0:
        return []
    array_start = text.find("[", marker_pos)
    if array_start < 0:
        return []

    candidates: list[dict] = []
    depth = 0
    obj_start: int | None = None
    in_string = False
    escape = False
    for idx in range(array_start + 1, len(text)):
        char = text[idx]
        if escape:
            escape = False
            continue
        if char == "\\" and in_string:
            escape = True
            continue
        if char == '"':
            in_string = not in_string
            continue
        if in_string:
            continue
        if char == "{":
            if depth == 0:
                obj_start = idx
            depth += 1
        elif char == "}":
            if depth > 0:
                depth -= 1
                if depth == 0 and obj_start is not None:
                    chunk = text[obj_start : idx + 1]
                    try:
                        obj = json.loads(chunk)
                    except Exception:
                        obj_start = None
                        continue
                    if isinstance(obj, dict):
                        candidates.append(obj)
                    obj_start = None
        elif char == "]" and depth == 0:
            break
    return candidates


def llm_repair_planner(
    profile: dict,
    generate_fn: Callable[[str], str],
) -> list[dict]:
    prompt = build_repair_planner_prompt(profile)
    parsed = parse_json_safely(generate_fn(prompt))
    if "parse_error" in parsed:
        return []
    candidates = parsed.get("repair_candidates", [])
    return candidates if isinstance(candidates, list) else []
