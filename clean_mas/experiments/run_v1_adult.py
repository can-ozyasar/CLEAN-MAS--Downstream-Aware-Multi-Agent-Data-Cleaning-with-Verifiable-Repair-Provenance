"""Run CLEAN-MAS V1 Adult experiment.

This script intentionally keeps LLM integration out of the critical path.
It gives a correct V1 backbone: split, corruption, baselines, Verifier,
harmful repair rejection test, ledger, and result tables.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd

from clean_mas.config import SEEDS
from clean_mas.corruption.injectors import make_adult_dirty_train
from clean_mas.data.adult import load_adult
from clean_mas.data.splits import make_train_validation_test_split
from clean_mas.evaluation.modeling import evaluate_model
from clean_mas.evaluation.repair_metrics import compute_cell_intervention_metrics, compute_label_noise_flag_metrics
from clean_mas.experiments.clean_mas_loop import (
    run_clean_mas,
    run_single_agent_without_verifier,
    run_without_verifier,
)
from clean_mas.operations.library import op_remove_duplicates
from clean_mas.utils.io import ensure_dir, save_json, save_table
from clean_mas.utils.metadata import add_cleanmas_row_id
from clean_mas.utils.random import set_seed
from clean_mas.verification.constraints import adult_constraints
from clean_mas.verification.ledger import summarize_repair_attempts


def standard_cleaning(X: pd.DataFrame, y: pd.Series) -> tuple[pd.DataFrame, pd.Series]:
    X_new, y_new, _ = op_remove_duplicates(X, y)
    return X_new, y_new


def summarize_ledger(ledger: list[dict]) -> dict:
    summary = summarize_repair_attempts(ledger)
    summary["llm_calls"] = 0
    return summary


def add_result(
    rows: list[dict],
    method: str,
    seed: int,
    metrics: dict,
    runtime_sec: float,
    ledger: list[dict] | None = None,
    repair_metrics: dict | None = None,
) -> None:
    row = {
        "seed": seed,
        "method": method,
        "runtime_sec": runtime_sec,
        "accuracy": metrics.get("accuracy"),
        "macro_f1": metrics.get("macro_f1"),
        "roc_auc": metrics.get("roc_auc"),
    }
    if ledger is not None:
        row.update(summarize_ledger(ledger))
    else:
        row.update(
            {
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
            }
        )
    if repair_metrics is not None:
        row.update(repair_metrics)
    else:
        row.update(
            {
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
        )
    rows.append(row)


def compute_repair_metrics(
    X_dirty: pd.DataFrame,
    X_repaired: pd.DataFrame,
    corruption_log: list[dict],
    ledger: list[dict] | None = None,
) -> dict:
    metrics = compute_cell_intervention_metrics(X_dirty, X_repaired, corruption_log)
    metrics.update(compute_label_noise_flag_metrics(ledger, corruption_log))
    return metrics


def run_seed(seed: int, output_dir: Path, model_type: str = "logreg") -> list[dict]:
    set_seed(seed)
    X, y = load_adult()
    X_train, X_val, X_test, y_train, y_val, y_test = make_train_validation_test_split(X, y, seed)
    X_train = add_cleanmas_row_id(X_train, start=0)
    X_val = add_cleanmas_row_id(X_val, start=1_000_000)
    X_test = add_cleanmas_row_id(X_test, start=2_000_000)

    X_dirty, y_dirty, corruption_log = make_adult_dirty_train(X_train, y_train, seed)
    save_json(corruption_log, output_dir / "raw" / f"adult_seed_{seed}_corruption_log.json")

    rows: list[dict] = []

    start = time.time()
    clean_reference = evaluate_model(X_train, y_train, X_test, y_test, model_type=model_type)
    add_result(rows, "Clean Train Reference", seed, clean_reference, time.time() - start)

    start = time.time()
    no_clean = evaluate_model(X_dirty, y_dirty, X_test, y_test, model_type=model_type)
    add_result(rows, "No Cleaning Dirty", seed, no_clean, time.time() - start)

    start = time.time()
    X_std, y_std = standard_cleaning(X_dirty, y_dirty)
    standard = evaluate_model(X_std, y_std, X_test, y_test, model_type=model_type)
    standard_repair = compute_repair_metrics(X_dirty, X_std, corruption_log)
    add_result(rows, "Standard Cleaning", seed, standard, time.time() - start, repair_metrics=standard_repair)

    start = time.time()
    X_single, y_single, ledger_single = run_single_agent_without_verifier(X_dirty, y_dirty)
    single = evaluate_model(X_single, y_single, X_test, y_test, model_type=model_type)
    save_json(ledger_single, output_dir / "raw" / f"adult_seed_{seed}_single_agent_ledger.json")
    single_repair = compute_repair_metrics(X_dirty, X_single, corruption_log, ledger_single)
    add_result(
        rows,
        "Single Agent without Verifier",
        seed,
        single,
        time.time() - start,
        ledger_single,
        single_repair,
    )

    start = time.time()
    X_nover, y_nover, ledger_nover = run_without_verifier(X_dirty, y_dirty)
    nover = evaluate_model(X_nover, y_nover, X_test, y_test, model_type=model_type)
    save_json(ledger_nover, output_dir / "raw" / f"adult_seed_{seed}_no_verifier_ledger.json")
    nover_repair = compute_repair_metrics(X_dirty, X_nover, corruption_log, ledger_nover)
    add_result(
        rows,
        "Multi-agent without Verifier",
        seed,
        nover,
        time.time() - start,
        ledger_nover,
        nover_repair,
    )

    start = time.time()
    X_det, y_det, ledger_det = run_clean_mas(
        X_dirty,
        y_dirty,
        X_val,
        y_val,
        constraint_fn=adult_constraints,
        max_repairs=8,
        model_type=model_type,
        include_harmful_test=False,
    )
    det = evaluate_model(X_det, y_det, X_test, y_test, model_type=model_type)
    save_json(ledger_det, output_dir / "raw" / f"adult_seed_{seed}_deterministic_planner_ledger.json")
    det_repair = compute_repair_metrics(X_dirty, X_det, corruption_log, ledger_det)
    add_result(
        rows,
        "Deterministic Planner + Verifier",
        seed,
        det,
        time.time() - start,
        ledger_det,
        det_repair,
    )

    start = time.time()
    X_no_down, y_no_down, ledger_no_down = run_clean_mas(
        X_dirty,
        y_dirty,
        X_val,
        y_val,
        constraint_fn=adult_constraints,
        max_repairs=8,
        model_type=model_type,
        include_harmful_test=True,
        use_downstream_objective=False,
    )
    no_down = evaluate_model(X_no_down, y_no_down, X_test, y_test, model_type=model_type)
    save_json(
        ledger_no_down,
        output_dir / "raw" / f"adult_seed_{seed}_without_downstream_objective_ledger.json",
    )
    no_down_repair = compute_repair_metrics(X_dirty, X_no_down, corruption_log, ledger_no_down)
    add_result(
        rows,
        "CLEAN-MAS without Downstream Objective",
        seed,
        no_down,
        time.time() - start,
        ledger_no_down,
        no_down_repair,
    )

    start = time.time()
    X_cm, y_cm, ledger_cm = run_clean_mas(
        X_dirty,
        y_dirty,
        X_val,
        y_val,
        constraint_fn=adult_constraints,
        max_repairs=8,
        model_type=model_type,
        include_harmful_test=True,
    )
    cm = evaluate_model(X_cm, y_cm, X_test, y_test, model_type=model_type)
    save_json(ledger_cm, output_dir / "raw" / f"adult_seed_{seed}_cleanmas_ledger.json")
    cm_repair = compute_repair_metrics(X_dirty, X_cm, corruption_log, ledger_cm)
    add_result(rows, "CLEAN-MAS Full", seed, cm, time.time() - start, ledger_cm, cm_repair)

    return rows


def make_summary(results: pd.DataFrame) -> pd.DataFrame:
    summary = (
        results.groupby("method")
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
            no_op_repairs_mean=("no_op_repairs", "mean"),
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
            runtime_sec_mean=("runtime_sec", "mean"),
        )
        .reset_index()
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default="results", help="Output directory")
    parser.add_argument("--model-type", default="logreg", choices=["logreg", "rf"])
    parser.add_argument("--seeds", nargs="*", type=int, default=SEEDS)
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    ensure_dir(output_dir / "raw")
    ensure_dir(output_dir / "tables")
    ensure_dir(output_dir / "figures")

    all_rows: list[dict] = []
    for seed in args.seeds:
        print(f"Running Adult V1 seed={seed}, model={args.model_type}")
        all_rows.extend(run_seed(seed, output_dir, model_type=args.model_type))

    results = pd.DataFrame(all_rows)
    save_table(results, output_dir / "tables" / "adult_v1_results.csv")
    summary = make_summary(results)
    save_table(summary, output_dir / "tables" / "adult_v1_summary.csv")
    print(summary)


if __name__ == "__main__":
    main()
