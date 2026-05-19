"""Subgroup safety audit for downstream models."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

from clean_mas.evaluation.modeling import evaluate_model


def _metric_or_nan(fn, y_true: pd.Series, preds: np.ndarray) -> float:
    try:
        return float(fn(y_true, preds))
    except Exception:
        return float("nan")


def evaluate_subgroup_performance(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_eval: pd.DataFrame,
    y_eval: pd.Series,
    sensitive_columns: list[str] | tuple[str, ...],
    dataset: str,
    method: str,
    seed: int,
    model_type: str = "logreg",
    min_group_size: int = 25,
) -> list[dict]:
    """Train a downstream model and report group-level predictive quality.

    This is not a legal or normative fairness claim. It is a safety audit that
    checks whether cleaning causes large subgroup performance drops.
    """
    available = [col for col in sensitive_columns if col in X_eval.columns and col in X_train.columns]
    if not available:
        return []

    evaluated = evaluate_model(
        X_train,
        y_train,
        X_eval,
        y_eval,
        model_type=model_type,
        return_model=True,
    )
    model = evaluated["model"]
    preds = model.predict(X_eval)
    rows: list[dict] = []

    for sensitive_col in available:
        group_values = X_eval[sensitive_col].fillna("<missing>").astype(str)
        group_rows = []
        for group_value, indices in group_values.groupby(group_values).groups.items():
            idx = list(indices)
            if len(idx) < min_group_size:
                continue
            y_group = y_eval.iloc[idx]
            preds_group = preds[idx]
            group_rows.append(
                {
                    "dataset": dataset,
                    "seed": seed,
                    "method": method,
                    "sensitive_column": sensitive_col,
                    "group": str(group_value),
                    "n": int(len(idx)),
                    "accuracy": _metric_or_nan(accuracy_score, y_group, preds_group),
                    "macro_f1": _metric_or_nan(
                        lambda yt, yp: f1_score(yt, yp, average="macro", zero_division=0),
                        y_group,
                        preds_group,
                    ),
                    "positive_prediction_rate": float(np.mean(preds_group)) if len(preds_group) else float("nan"),
                    "overall_accuracy": float(evaluated.get("accuracy", np.nan)),
                    "overall_macro_f1": float(evaluated.get("macro_f1", np.nan)),
                }
            )
        if group_rows:
            macro_values = [row["macro_f1"] for row in group_rows if not np.isnan(row["macro_f1"])]
            min_macro = float(min(macro_values)) if macro_values else float("nan")
            max_macro = float(max(macro_values)) if macro_values else float("nan")
            disparity = max_macro - min_macro if not np.isnan(min_macro) and not np.isnan(max_macro) else float("nan")
            for row in group_rows:
                row["macro_f1_gap_from_best_group"] = (
                    float(max_macro - row["macro_f1"]) if not np.isnan(max_macro) else float("nan")
                )
                row["macro_f1_group_disparity"] = float(disparity)
            rows.extend(group_rows)
    return rows
