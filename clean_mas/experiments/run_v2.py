"""Run CLEAN-MAS V2 experiments across multiple tabular datasets."""

from __future__ import annotations

import argparse
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd

from clean_mas.config import SEEDS
from clean_mas.corruption.injectors import make_adult_dirty_train, make_generic_dirty_train
from clean_mas.data.adult import load_adult
from clean_mas.data.credit_g import load_credit_g
from clean_mas.data.openml_generic import load_openml_classification
from clean_mas.data.splits import make_train_validation_test_split
from clean_mas.agents.profiling import profile_dataset
from clean_mas.agents.quality import inspect_data_quality
from clean_mas.evaluation.fairness import evaluate_subgroup_performance
from clean_mas.evaluation.modeling import evaluate_model
from clean_mas.evaluation.repair_metrics import compute_cell_intervention_metrics, compute_label_noise_flag_metrics
from clean_mas.agents.llm_planner import HuggingFaceLLMPlanner
from clean_mas.experiments.clean_mas_loop import (
    run_clean_mas,
    run_single_agent_without_verifier,
    run_without_verifier,
)
from clean_mas.operations.library import op_remove_duplicates
from clean_mas.utils.io import ensure_dir, save_json, save_table
from clean_mas.utils.metadata import add_cleanmas_row_id
from clean_mas.utils.random import set_seed
from clean_mas.verification.constraints import adult_constraints, generic_numeric_constraints
from clean_mas.verification.ledger import summarize_repair_attempts


@dataclass(frozen=True)
class DatasetSpec:
    name: str
    loader: Callable[[], tuple[pd.DataFrame, pd.Series]]
    corruptor: Callable[[pd.DataFrame, pd.Series, int], tuple[pd.DataFrame, pd.Series, list[dict]]]
    constraint_fn: Callable[[pd.DataFrame], dict[str, int]]
    sensitive_columns: tuple[str, ...] = ()
    operation_utility: dict | None = None


def standard_cleaning(X: pd.DataFrame, y: pd.Series) -> tuple[pd.DataFrame, pd.Series]:
    X_new, y_new, _ = op_remove_duplicates(X, y)
    return X_new, y_new


def summarize_ledger(ledger: list[dict]) -> dict:
    summary = summarize_repair_attempts(ledger)
    summary["llm_calls"] = 0
    summary["llm_failures"] = 0
    return summary


def empty_repair_summary() -> dict:
    return {
        "applied_repairs": 0,
        "accepted_repairs": 0,
        "rejected_repairs": 0,
        "no_op_repairs": 0,
        "error_repairs": 0,
        "attempted_repairs": 0,
        "invalid_repair_rate": 0.0,
        "rollback_rate": 0.0,
        "attempted_weighted_edit_cost_mean": 0.0,
        "applied_weighted_edit_cost_mean": 0.0,
        "rejected_weighted_edit_cost_mean": 0.0,
        "llm_calls": 0,
        "llm_failures": 0,
    }


def empty_cell_metrics() -> dict:
    return {
        "corrupted_cell_count": 0,
        "changed_cell_count": 0,
        "cell_repair_tp": 0,
        "cell_repair_fp": 0,
        "cell_repair_fn": 0,
        "cell_repair_precision": 0.0,
        "cell_repair_recall": 0.0,
        "cell_repair_f1": 0.0,
        "cell_exact_repair_accuracy": 0.0,
        "duplicate_row_corruption_count": 0,
        "duplicate_source_row_count": 0,
        "duplicate_extra_rows_before": 0,
        "duplicate_extra_rows_after": 0,
        "duplicate_rows_removed": 0,
        "duplicate_row_removal_recall": 0.0,
        "label_noise_count": 0,
        "flagged_label_count": 0,
        "label_noise_flag_tp": 0,
        "label_noise_flag_fp": 0,
        "label_noise_flag_fn": 0,
        "label_noise_flag_precision": 0.0,
        "label_noise_flag_recall": 0.0,
        "label_noise_flag_f1": 0.0,
    }


def compute_repair_metrics(
    X_dirty: pd.DataFrame,
    X_repaired: pd.DataFrame,
    corruption_log: list[dict],
    ledger: list[dict] | None = None,
) -> dict:
    metrics = compute_cell_intervention_metrics(X_dirty, X_repaired, corruption_log)
    metrics.update(compute_label_noise_flag_metrics(ledger, corruption_log))
    return metrics


def add_result(
    rows: list[dict],
    dataset: str,
    method: str,
    seed: int,
    metrics: dict,
    runtime_sec: float,
    ledger: list[dict] | None = None,
    repair_metrics: dict | None = None,
    llm_calls: int = 0,
    llm_failures: int = 0,
) -> None:
    row = {
        "dataset": dataset,
        "seed": seed,
        "method": method,
        "runtime_sec": runtime_sec,
        "accuracy": metrics.get("accuracy"),
        "macro_f1": metrics.get("macro_f1"),
        "roc_auc": metrics.get("roc_auc"),
    }
    row.update(summarize_ledger(ledger) if ledger is not None else empty_repair_summary())
    row["llm_calls"] = llm_calls
    row["llm_failures"] = llm_failures
    row.update(repair_metrics if repair_metrics is not None else empty_cell_metrics())
    rows.append(row)


def planner_call_delta(planner: object | None, before_calls: int, before_failures: int) -> tuple[int, int]:
    if planner is None:
        return 0, 0
    return (
        int(getattr(planner, "calls", 0)) - before_calls,
        int(getattr(planner, "failures", 0)) - before_failures,
    )


def record_fairness_audit(
    fairness_rows: list[dict] | None,
    spec: DatasetSpec,
    seed: int,
    method: str,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    model_type: str,
) -> None:
    if fairness_rows is None or not spec.sensitive_columns:
        return
    fairness_rows.extend(
        evaluate_subgroup_performance(
            X_train,
            y_train,
            X_test,
            y_test,
            sensitive_columns=spec.sensitive_columns,
            dataset=spec.name,
            method=method,
            seed=seed,
            model_type=model_type,
        )
    )


def default_operation_utility(spec: DatasetSpec) -> dict:
    """Dataset-level utility priors inspired by prior validation behavior.

    These are intentionally small nudges, not hard rules. The verifier remains
    the final authority.
    """
    return dict(spec.operation_utility or {})


def run_dataset_seed(
    spec: DatasetSpec,
    seed: int,
    output_dir: Path,
    model_type: str,
    max_repairs: int,
    llm_planner: HuggingFaceLLMPlanner | None = None,
    include_deterministic_methods: bool = True,
    rank_llm_candidates: bool = True,
    include_memory_ablation: bool = False,
    fairness_rows: list[dict] | None = None,
    include_constraint_suggestions: bool = False,
    use_operation_utility: bool = True,
    use_pilot_verifier: bool = True,
) -> list[dict]:
    set_seed(seed)
    X, y = spec.loader()
    X_train, X_val, X_test, y_train, y_val, y_test = make_train_validation_test_split(X, y, seed)
    X_train = add_cleanmas_row_id(X_train, start=0)
    X_val = add_cleanmas_row_id(X_val, start=1_000_000)
    X_test = add_cleanmas_row_id(X_test, start=2_000_000)

    X_dirty, y_dirty, corruption_log = spec.corruptor(X_train, y_train, seed)
    prefix = f"{spec.name}_seed_{seed}"
    save_json(corruption_log, output_dir / "raw" / f"{prefix}_corruption_log.json")
    quality_report = inspect_data_quality(X_dirty)
    save_json(quality_report, output_dir / "raw" / f"{prefix}_quality_inspection.json")

    if include_constraint_suggestions and llm_planner is not None:
        suggestion_profile = profile_dataset(X_dirty)
        suggestion_profile["quality_inspection"] = quality_report
        suggestions = llm_planner.suggest_constraints(suggestion_profile)
        save_json(
            suggestions,
            output_dir / "raw" / f"{prefix}_llm_constraint_suggestions.json",
        )

    rows: list[dict] = []
    utility_prior = default_operation_utility(spec) if use_operation_utility else None
    if utility_prior:
        save_json(utility_prior, output_dir / "raw" / f"{prefix}_operation_utility.json")

    start = time.time()
    clean_reference = evaluate_model(X_train, y_train, X_test, y_test, model_type=model_type)
    add_result(rows, spec.name, "Clean Train Reference", seed, clean_reference, time.time() - start)
    record_fairness_audit(
        fairness_rows, spec, seed, "Clean Train Reference", X_train, y_train, X_test, y_test, model_type
    )

    start = time.time()
    no_clean = evaluate_model(X_dirty, y_dirty, X_test, y_test, model_type=model_type)
    add_result(rows, spec.name, "No Cleaning Dirty", seed, no_clean, time.time() - start)
    record_fairness_audit(
        fairness_rows, spec, seed, "No Cleaning Dirty", X_dirty, y_dirty, X_test, y_test, model_type
    )

    start = time.time()
    X_std, y_std = standard_cleaning(X_dirty, y_dirty)
    standard = evaluate_model(X_std, y_std, X_test, y_test, model_type=model_type)
    standard_repair = compute_repair_metrics(X_dirty, X_std, corruption_log)
    add_result(
        rows,
        spec.name,
        "Standard Cleaning",
        seed,
        standard,
        time.time() - start,
        repair_metrics=standard_repair,
    )
    record_fairness_audit(
        fairness_rows, spec, seed, "Standard Cleaning", X_std, y_std, X_test, y_test, model_type
    )

    if include_deterministic_methods:
        start = time.time()
        X_single, y_single, ledger_single = run_single_agent_without_verifier(X_dirty, y_dirty)
        single = evaluate_model(X_single, y_single, X_test, y_test, model_type=model_type)
        save_json(ledger_single, output_dir / "raw" / f"{prefix}_single_agent_ledger.json")
        single_repair = compute_repair_metrics(X_dirty, X_single, corruption_log, ledger_single)
        add_result(
            rows,
            spec.name,
            "Single Agent without Verifier",
            seed,
            single,
            time.time() - start,
            ledger_single,
            single_repair,
        )
        record_fairness_audit(
            fairness_rows,
            spec,
            seed,
            "Single Agent without Verifier",
            X_single,
            y_single,
            X_test,
            y_test,
            model_type,
        )

        start = time.time()
        X_nover, y_nover, ledger_nover = run_without_verifier(X_dirty, y_dirty, max_repairs=max_repairs)
        nover = evaluate_model(X_nover, y_nover, X_test, y_test, model_type=model_type)
        save_json(ledger_nover, output_dir / "raw" / f"{prefix}_no_verifier_ledger.json")
        nover_repair = compute_repair_metrics(X_dirty, X_nover, corruption_log, ledger_nover)
        add_result(
            rows,
            spec.name,
            "Multi-agent without Verifier",
            seed,
            nover,
            time.time() - start,
            ledger_nover,
            nover_repair,
        )
        record_fairness_audit(
            fairness_rows,
            spec,
            seed,
            "Multi-agent without Verifier",
            X_nover,
            y_nover,
            X_test,
            y_test,
            model_type,
        )

        start = time.time()
        X_det, y_det, ledger_det = run_clean_mas(
            X_dirty,
            y_dirty,
            X_val,
            y_val,
            constraint_fn=spec.constraint_fn,
            max_repairs=max_repairs,
            model_type=model_type,
            include_harmful_test=False,
        )
        det = evaluate_model(X_det, y_det, X_test, y_test, model_type=model_type)
        save_json(ledger_det, output_dir / "raw" / f"{prefix}_deterministic_planner_ledger.json")
        det_repair = compute_repair_metrics(X_dirty, X_det, corruption_log, ledger_det)
        add_result(
            rows,
            spec.name,
            "Deterministic Planner + Verifier",
            seed,
            det,
            time.time() - start,
            ledger_det,
            det_repair,
        )
        record_fairness_audit(
            fairness_rows,
            spec,
            seed,
            "Deterministic Planner + Verifier",
            X_det,
            y_det,
            X_test,
            y_test,
            model_type,
        )

        start = time.time()
        X_no_down, y_no_down, ledger_no_down = run_clean_mas(
            X_dirty,
            y_dirty,
            X_val,
            y_val,
            constraint_fn=spec.constraint_fn,
            max_repairs=max_repairs,
            model_type=model_type,
            include_harmful_test=True,
            use_downstream_objective=False,
        )
        no_down = evaluate_model(X_no_down, y_no_down, X_test, y_test, model_type=model_type)
        save_json(ledger_no_down, output_dir / "raw" / f"{prefix}_without_downstream_objective_ledger.json")
        no_down_repair = compute_repair_metrics(X_dirty, X_no_down, corruption_log, ledger_no_down)
        add_result(
            rows,
            spec.name,
            "CLEAN-MAS without Downstream Objective",
            seed,
            no_down,
            time.time() - start,
            ledger_no_down,
            no_down_repair,
        )
        record_fairness_audit(
            fairness_rows,
            spec,
            seed,
            "CLEAN-MAS without Downstream Objective",
            X_no_down,
            y_no_down,
            X_test,
            y_test,
            model_type,
        )

        start = time.time()
        X_cm, y_cm, ledger_cm = run_clean_mas(
            X_dirty,
            y_dirty,
            X_val,
            y_val,
            constraint_fn=spec.constraint_fn,
            max_repairs=max_repairs,
            model_type=model_type,
            include_harmful_test=True,
        )
        cm = evaluate_model(X_cm, y_cm, X_test, y_test, model_type=model_type)
        save_json(ledger_cm, output_dir / "raw" / f"{prefix}_cleanmas_ledger.json")
        cm_repair = compute_repair_metrics(X_dirty, X_cm, corruption_log, ledger_cm)
        add_result(
            rows,
            spec.name,
            "CLEAN-MAS Full",
            seed,
            cm,
            time.time() - start,
            ledger_cm,
            cm_repair,
        )
        record_fairness_audit(
            fairness_rows,
            spec,
            seed,
            "CLEAN-MAS Full",
            X_cm,
            y_cm,
            X_test,
            y_test,
            model_type,
        )

    if llm_planner is not None:
        start = time.time()
        before_calls = int(getattr(llm_planner, "calls", 0))
        before_failures = int(getattr(llm_planner, "failures", 0))
        X_llm_single, y_llm_single, ledger_llm_single = run_single_agent_without_verifier(
            X_dirty,
            y_dirty,
            planner_fn=llm_planner,
            use_repair_memory=True,
            rank_candidates=rank_llm_candidates,
            operation_utility=utility_prior,
        )
        llm_single = evaluate_model(X_llm_single, y_llm_single, X_test, y_test, model_type=model_type)
        save_json(ledger_llm_single, output_dir / "raw" / f"{prefix}_llm_single_agent_ledger.json")
        llm_single_repair = compute_repair_metrics(X_dirty, X_llm_single, corruption_log, ledger_llm_single)
        calls, failures = planner_call_delta(llm_planner, before_calls, before_failures)
        add_result(
            rows,
            spec.name,
            "LLM Single Agent without Verifier",
            seed,
            llm_single,
            time.time() - start,
            ledger_llm_single,
            llm_single_repair,
            llm_calls=calls,
            llm_failures=failures,
        )
        record_fairness_audit(
            fairness_rows,
            spec,
            seed,
            "LLM Single Agent without Verifier",
            X_llm_single,
            y_llm_single,
            X_test,
            y_test,
            model_type,
        )

        start = time.time()
        before_calls = int(getattr(llm_planner, "calls", 0))
        before_failures = int(getattr(llm_planner, "failures", 0))
        X_llm_nover, y_llm_nover, ledger_llm_nover = run_without_verifier(
            X_dirty,
            y_dirty,
            max_repairs=max_repairs,
            planner_fn=llm_planner,
            use_repair_memory=True,
            rank_candidates=rank_llm_candidates,
            operation_utility=utility_prior,
        )
        llm_nover = evaluate_model(X_llm_nover, y_llm_nover, X_test, y_test, model_type=model_type)
        save_json(ledger_llm_nover, output_dir / "raw" / f"{prefix}_llm_no_verifier_ledger.json")
        llm_nover_repair = compute_repair_metrics(X_dirty, X_llm_nover, corruption_log, ledger_llm_nover)
        calls, failures = planner_call_delta(llm_planner, before_calls, before_failures)
        add_result(
            rows,
            spec.name,
            "LLM Multi-agent without Verifier",
            seed,
            llm_nover,
            time.time() - start,
            ledger_llm_nover,
            llm_nover_repair,
            llm_calls=calls,
            llm_failures=failures,
        )
        record_fairness_audit(
            fairness_rows,
            spec,
            seed,
            "LLM Multi-agent without Verifier",
            X_llm_nover,
            y_llm_nover,
            X_test,
            y_test,
            model_type,
        )

        start = time.time()
        before_calls = int(getattr(llm_planner, "calls", 0))
        before_failures = int(getattr(llm_planner, "failures", 0))
        X_llm_det, y_llm_det, ledger_llm_det = run_clean_mas(
            X_dirty,
            y_dirty,
            X_val,
            y_val,
            constraint_fn=spec.constraint_fn,
            planner_fn=llm_planner,
            max_repairs=max_repairs,
            model_type=model_type,
            include_harmful_test=False,
            use_repair_memory=True,
            rank_candidates=rank_llm_candidates,
            operation_utility=utility_prior,
            use_pilot_verifier=use_pilot_verifier,
        )
        llm_det = evaluate_model(X_llm_det, y_llm_det, X_test, y_test, model_type=model_type)
        save_json(ledger_llm_det, output_dir / "raw" / f"{prefix}_llm_planner_verifier_ledger.json")
        llm_det_repair = compute_repair_metrics(X_dirty, X_llm_det, corruption_log, ledger_llm_det)
        calls, failures = planner_call_delta(llm_planner, before_calls, before_failures)
        add_result(
            rows,
            spec.name,
            "LLM Planner + Verifier",
            seed,
            llm_det,
            time.time() - start,
            ledger_llm_det,
            llm_det_repair,
            llm_calls=calls,
            llm_failures=failures,
        )
        record_fairness_audit(
            fairness_rows,
            spec,
            seed,
            "LLM Planner + Verifier",
            X_llm_det,
            y_llm_det,
            X_test,
            y_test,
            model_type,
        )

        start = time.time()
        before_calls = int(getattr(llm_planner, "calls", 0))
        before_failures = int(getattr(llm_planner, "failures", 0))
        X_llm_no_down, y_llm_no_down, ledger_llm_no_down = run_clean_mas(
            X_dirty,
            y_dirty,
            X_val,
            y_val,
            constraint_fn=spec.constraint_fn,
            planner_fn=llm_planner,
            max_repairs=max_repairs,
            model_type=model_type,
            include_harmful_test=True,
            use_downstream_objective=False,
            use_repair_memory=True,
            rank_candidates=rank_llm_candidates,
            operation_utility=utility_prior,
            use_pilot_verifier=False,
        )
        llm_no_down = evaluate_model(X_llm_no_down, y_llm_no_down, X_test, y_test, model_type=model_type)
        save_json(
            ledger_llm_no_down,
            output_dir / "raw" / f"{prefix}_llm_without_downstream_objective_ledger.json",
        )
        llm_no_down_repair = compute_repair_metrics(X_dirty, X_llm_no_down, corruption_log, ledger_llm_no_down)
        calls, failures = planner_call_delta(llm_planner, before_calls, before_failures)
        add_result(
            rows,
            spec.name,
            "LLM CLEAN-MAS without Downstream Objective",
            seed,
            llm_no_down,
            time.time() - start,
            ledger_llm_no_down,
            llm_no_down_repair,
            llm_calls=calls,
            llm_failures=failures,
        )
        record_fairness_audit(
            fairness_rows,
            spec,
            seed,
            "LLM CLEAN-MAS without Downstream Objective",
            X_llm_no_down,
            y_llm_no_down,
            X_test,
            y_test,
            model_type,
        )

        start = time.time()
        before_calls = int(getattr(llm_planner, "calls", 0))
        before_failures = int(getattr(llm_planner, "failures", 0))
        X_llm_cm, y_llm_cm, ledger_llm_cm = run_clean_mas(
            X_dirty,
            y_dirty,
            X_val,
            y_val,
            constraint_fn=spec.constraint_fn,
            planner_fn=llm_planner,
            max_repairs=max_repairs,
            model_type=model_type,
            include_harmful_test=True,
            use_repair_memory=True,
            rank_candidates=rank_llm_candidates,
            operation_utility=utility_prior,
            use_pilot_verifier=use_pilot_verifier,
        )
        llm_cm = evaluate_model(X_llm_cm, y_llm_cm, X_test, y_test, model_type=model_type)
        save_json(ledger_llm_cm, output_dir / "raw" / f"{prefix}_llm_cleanmas_ledger.json")
        llm_cm_repair = compute_repair_metrics(X_dirty, X_llm_cm, corruption_log, ledger_llm_cm)
        calls, failures = planner_call_delta(llm_planner, before_calls, before_failures)
        add_result(
            rows,
            spec.name,
            "LLM CLEAN-MAS Full",
            seed,
            llm_cm,
            time.time() - start,
            ledger_llm_cm,
            llm_cm_repair,
            llm_calls=calls,
            llm_failures=failures,
        )
        record_fairness_audit(
            fairness_rows,
            spec,
            seed,
            "LLM CLEAN-MAS Full",
            X_llm_cm,
            y_llm_cm,
            X_test,
            y_test,
            model_type,
        )
        if include_memory_ablation:
            start = time.time()
            before_calls = int(getattr(llm_planner, "calls", 0))
            before_failures = int(getattr(llm_planner, "failures", 0))
            X_llm_no_mem, y_llm_no_mem, ledger_llm_no_mem = run_clean_mas(
                X_dirty,
                y_dirty,
                X_val,
                y_val,
                constraint_fn=spec.constraint_fn,
                planner_fn=llm_planner,
                max_repairs=max_repairs,
                model_type=model_type,
                include_harmful_test=True,
                use_repair_memory=False,
                rank_candidates=rank_llm_candidates,
                operation_utility=utility_prior,
                use_pilot_verifier=use_pilot_verifier,
            )
            llm_no_mem = evaluate_model(X_llm_no_mem, y_llm_no_mem, X_test, y_test, model_type=model_type)
            save_json(ledger_llm_no_mem, output_dir / "raw" / f"{prefix}_llm_cleanmas_no_memory_ledger.json")
            llm_no_mem_repair = compute_repair_metrics(X_dirty, X_llm_no_mem, corruption_log, ledger_llm_no_mem)
            calls, failures = planner_call_delta(llm_planner, before_calls, before_failures)
            add_result(
                rows,
                spec.name,
                "LLM CLEAN-MAS Full without Memory",
                seed,
                llm_no_mem,
                time.time() - start,
                ledger_llm_no_mem,
                llm_no_mem_repair,
                llm_calls=calls,
                llm_failures=failures,
            )
            record_fairness_audit(
                fairness_rows,
                spec,
                seed,
                "LLM CLEAN-MAS Full without Memory",
                X_llm_no_mem,
                y_llm_no_mem,
                X_test,
                y_test,
                model_type,
            )
    return rows


def make_summary(results: pd.DataFrame) -> pd.DataFrame:
    return (
        results.groupby(["dataset", "method"])
        .agg(
            accuracy_mean=("accuracy", "mean"),
            accuracy_std=("accuracy", "std"),
            macro_f1_mean=("macro_f1", "mean"),
            macro_f1_std=("macro_f1", "std"),
            roc_auc_mean=("roc_auc", "mean"),
            roc_auc_std=("roc_auc", "std"),
            invalid_repair_rate_mean=("invalid_repair_rate", "mean"),
            rollback_rate_mean=("rollback_rate", "mean"),
            applied_repairs_mean=("applied_repairs", "mean"),
            rejected_repairs_mean=("rejected_repairs", "mean"),
            no_op_repairs_mean=("no_op_repairs", "mean"),
            error_repairs_mean=("error_repairs", "mean"),
            attempted_repairs_mean=("attempted_repairs", "mean"),
            attempted_weighted_edit_cost_mean=("attempted_weighted_edit_cost_mean", "mean"),
            applied_weighted_edit_cost_mean=("applied_weighted_edit_cost_mean", "mean"),
            rejected_weighted_edit_cost_mean=("rejected_weighted_edit_cost_mean", "mean"),
            cell_repair_precision_mean=("cell_repair_precision", "mean"),
            cell_repair_recall_mean=("cell_repair_recall", "mean"),
            cell_repair_f1_mean=("cell_repair_f1", "mean"),
            cell_exact_repair_accuracy_mean=("cell_exact_repair_accuracy", "mean"),
            duplicate_row_removal_recall_mean=("duplicate_row_removal_recall", "mean"),
            duplicate_rows_removed_mean=("duplicate_rows_removed", "mean"),
            label_noise_count_mean=("label_noise_count", "mean"),
            flagged_label_count_mean=("flagged_label_count", "mean"),
            label_noise_flag_precision_mean=("label_noise_flag_precision", "mean"),
            label_noise_flag_recall_mean=("label_noise_flag_recall", "mean"),
            label_noise_flag_f1_mean=("label_noise_flag_f1", "mean"),
            llm_calls_mean=("llm_calls", "mean"),
            llm_failures_mean=("llm_failures", "mean"),
            runtime_sec_mean=("runtime_sec", "mean"),
        )
        .reset_index()
    )


def make_fairness_summary(fairness: pd.DataFrame) -> pd.DataFrame:
    if fairness.empty:
        return fairness
    return (
        fairness.groupby(["dataset", "method", "sensitive_column"])
        .agg(
            group_count=("group", "count"),
            min_group_macro_f1=("macro_f1", "min"),
            max_group_macro_f1=("macro_f1", "max"),
            mean_group_macro_f1=("macro_f1", "mean"),
            macro_f1_group_disparity=("macro_f1_group_disparity", "max"),
            min_positive_prediction_rate=("positive_prediction_rate", "min"),
            max_positive_prediction_rate=("positive_prediction_rate", "max"),
        )
        .reset_index()
    )


def build_dataset_specs(dataset_names: list[str]) -> list[DatasetSpec]:
    specs: list[DatasetSpec] = []
    for name in dataset_names:
        if name == "adult":
            specs.append(
                DatasetSpec(
                    name="adult",
                    loader=load_adult,
                    corruptor=make_adult_dirty_train,
                    constraint_fn=adult_constraints,
                    sensitive_columns=("sex", "race"),
                    operation_utility={
                        "remove_duplicates::None": 0.05,
                        "impute_missing::occupation": 0.04,
                        "impute_missing::workclass": 0.04,
                        "impute_missing::native-country": 0.02,
                        "standardize_category::workclass": 0.01,
                        "cap_outliers::hours-per-week": -0.08,
                        "cap_outliers::fnlwgt": -0.04,
                        "cap_outliers::education-num": -0.03,
                    },
                )
            )
        elif name == "credit_g":
            specs.append(
                DatasetSpec(
                    name="credit_g",
                    loader=load_credit_g,
                    corruptor=make_generic_dirty_train,
                    constraint_fn=generic_numeric_constraints,
                    sensitive_columns=("personal_status",),
                    operation_utility={
                        "standardize_category::checking_status": 0.12,
                        "cap_outliers::credit_amount": 0.08,
                        "impute_missing::checking_status": 0.04,
                        "impute_missing::credit_history": 0.04,
                        "remove_duplicates::None": 0.03,
                        "cap_outliers::duration": -0.02,
                        "cap_outliers::age": -0.02,
                    },
                )
            )
        elif name.startswith("openml:"):
            data_id = int(name.split(":", 1)[1])
            specs.append(
                DatasetSpec(
                    name=f"openml_{data_id}",
                    loader=lambda data_id=data_id: load_openml_classification(data_id),
                    corruptor=make_generic_dirty_train,
                    constraint_fn=generic_numeric_constraints,
                )
            )
        else:
            raise ValueError(f"Unknown dataset spec: {name}")
    return specs


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default="results_v2", help="Output directory")
    parser.add_argument("--model-type", default="logreg", choices=["logreg", "rf"])
    parser.add_argument("--seeds", nargs="*", type=int, default=SEEDS)
    parser.add_argument("--datasets", nargs="*", default=["adult", "credit_g"])
    parser.add_argument("--max-repairs", type=int, default=8)
    parser.add_argument("--planner", choices=["deterministic", "llm", "both"], default="deterministic")
    parser.add_argument("--llm-model", default="microsoft/Phi-3.5-mini-instruct")
    parser.add_argument("--llm-max-new-tokens", type=int, default=512)
    parser.add_argument("--llm-4bit", action="store_true")
    parser.add_argument("--llm-device", choices=["auto", "cuda", "cpu"], default="auto")
    parser.add_argument("--llm-trust-remote-code", action="store_true")
    parser.add_argument("--llm-disable-cache", action="store_true")
    parser.add_argument("--llm-self-consistency", type=int, default=1)
    parser.add_argument("--llm-self-consistency-temperature", type=float, default=0.2)
    parser.add_argument("--disable-candidate-ranking", action="store_true")
    parser.add_argument("--include-memory-ablation", action="store_true")
    parser.add_argument("--include-fairness-audit", action="store_true")
    parser.add_argument("--include-constraint-suggestions", action="store_true")
    parser.add_argument("--disable-operation-utility", action="store_true")
    parser.add_argument("--disable-pilot-verifier", action="store_true")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    ensure_dir(output_dir / "raw")
    ensure_dir(output_dir / "tables")
    ensure_dir(output_dir / "figures")

    all_rows: list[dict] = []
    fairness_rows: list[dict] = []
    llm_planner = None
    if args.planner in {"llm", "both"}:
        print(f"Loading LLM planner: {args.llm_model}")
        llm_planner = HuggingFaceLLMPlanner(
            model_name=args.llm_model,
            max_new_tokens=args.llm_max_new_tokens,
            use_4bit=args.llm_4bit,
            device=args.llm_device,
            trust_remote_code=args.llm_trust_remote_code,
            use_cache=not args.llm_disable_cache,
            fallback_to_deterministic=True,
            fallback_on_empty_candidates=False,
            self_consistency_samples=args.llm_self_consistency,
            self_consistency_temperature=args.llm_self_consistency_temperature,
        )
        save_json(
            {
                "model_name": args.llm_model,
                "max_new_tokens": args.llm_max_new_tokens,
                "use_4bit": args.llm_4bit,
                "requested_device": args.llm_device,
                "resolved_device": getattr(llm_planner, "resolved_device", "unknown"),
                "trust_remote_code": args.llm_trust_remote_code,
                "use_cache": not args.llm_disable_cache,
                "self_consistency_samples": args.llm_self_consistency,
                "self_consistency_temperature": args.llm_self_consistency_temperature,
                "candidate_ranking": not args.disable_candidate_ranking,
                "include_memory_ablation": args.include_memory_ablation,
                "include_fairness_audit": args.include_fairness_audit,
                "include_constraint_suggestions": args.include_constraint_suggestions,
                "operation_utility": not args.disable_operation_utility,
                "pilot_verifier": not args.disable_pilot_verifier,
                "load_failed": getattr(llm_planner, "load_failed", False),
                "load_error": getattr(llm_planner, "last_error", ""),
            },
            output_dir / "raw" / "llm_planner_config.json",
        )

    for spec in build_dataset_specs(args.datasets):
        for seed in args.seeds:
            print(f"Running V2 dataset={spec.name}, seed={seed}, model={args.model_type}")
            all_rows.extend(
                run_dataset_seed(
                    spec,
                    seed,
                    output_dir,
                    model_type=args.model_type,
                    max_repairs=args.max_repairs,
                    llm_planner=llm_planner,
                    include_deterministic_methods=args.planner in {"deterministic", "both"},
                    rank_llm_candidates=not args.disable_candidate_ranking,
                    include_memory_ablation=args.include_memory_ablation,
                    fairness_rows=fairness_rows if args.include_fairness_audit else None,
                    include_constraint_suggestions=args.include_constraint_suggestions,
                    use_operation_utility=not args.disable_operation_utility,
                    use_pilot_verifier=not args.disable_pilot_verifier,
                )
            )

    if llm_planner is not None:
        save_json(
            {
                "model_name": args.llm_model,
                "max_new_tokens": args.llm_max_new_tokens,
                "use_4bit": args.llm_4bit,
                "requested_device": args.llm_device,
                "resolved_device": getattr(llm_planner, "resolved_device", "unknown"),
                "trust_remote_code": args.llm_trust_remote_code,
                "use_cache": not args.llm_disable_cache,
                "self_consistency_samples": args.llm_self_consistency,
                "self_consistency_temperature": args.llm_self_consistency_temperature,
                "candidate_ranking": not args.disable_candidate_ranking,
                "include_memory_ablation": args.include_memory_ablation,
                "include_fairness_audit": args.include_fairness_audit,
                "include_constraint_suggestions": args.include_constraint_suggestions,
                "operation_utility": not args.disable_operation_utility,
                "pilot_verifier": not args.disable_pilot_verifier,
                "load_failed": getattr(llm_planner, "load_failed", False),
                "load_error": getattr(llm_planner, "last_error", ""),
                "total_calls": getattr(llm_planner, "calls", 0),
                "total_failures": getattr(llm_planner, "failures", 0),
                "events": getattr(llm_planner, "events", []),
            },
            output_dir / "raw" / "llm_planner_trace.json",
        )

    results = pd.DataFrame(all_rows)
    save_table(results, output_dir / "tables" / "v2_results.csv")
    summary = make_summary(results)
    save_table(summary, output_dir / "tables" / "v2_summary.csv")
    if args.include_fairness_audit:
        fairness = pd.DataFrame(fairness_rows)
        save_table(fairness, output_dir / "tables" / "fairness_audit.csv")
        save_table(make_fairness_summary(fairness), output_dir / "tables" / "fairness_summary.csv")
    print(summary)


if __name__ == "__main__":
    main()
