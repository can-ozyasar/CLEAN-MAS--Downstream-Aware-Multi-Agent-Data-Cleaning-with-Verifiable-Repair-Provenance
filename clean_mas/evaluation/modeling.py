"""Downstream ML evaluation utilities."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from clean_mas.utils.metadata import feature_columns


def _make_one_hot_encoder() -> OneHotEncoder:
    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:
        return OneHotEncoder(handle_unknown="ignore", sparse=False)


def get_column_types(X: pd.DataFrame) -> tuple[list[str], list[str]]:
    X_features = X[feature_columns(X)]
    categorical_cols = X_features.select_dtypes(include=["object", "category", "bool"]).columns.tolist()
    numeric_cols = X_features.select_dtypes(include=["int64", "float64", "int32", "float32"]).columns.tolist()
    return numeric_cols, categorical_cols


def build_preprocessing_pipeline(X: pd.DataFrame) -> ColumnTransformer:
    numeric_cols, categorical_cols = get_column_types(X)

    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", _make_one_hot_encoder()),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_cols),
            ("cat", categorical_transformer, categorical_cols),
        ],
        remainder="drop",
    )


def build_model_pipeline(X: pd.DataFrame, model_type: str = "logreg") -> Pipeline:
    preprocessor = build_preprocessing_pipeline(X)
    if model_type == "logreg":
        model = LogisticRegression(max_iter=1000, class_weight="balanced", solver="lbfgs")
    elif model_type == "rf":
        model = RandomForestClassifier(
            n_estimators=150,
            random_state=42,
            class_weight="balanced",
            n_jobs=-1,
        )
    else:
        raise ValueError(f"Unknown model_type: {model_type}")

    return Pipeline(steps=[("preprocessor", preprocessor), ("model", model)])


def evaluate_model(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_eval: pd.DataFrame,
    y_eval: pd.Series,
    model_type: str = "logreg",
    return_model: bool = False,
) -> dict:
    schema_frame = pd.concat(
        [
            X_train[feature_columns(X_train)].reset_index(drop=True),
            X_eval[feature_columns(X_eval)].reset_index(drop=True),
        ],
        axis=0,
        ignore_index=True,
    )
    model = build_model_pipeline(schema_frame, model_type=model_type)
    model.fit(X_train, y_train)
    preds = model.predict(X_eval)

    result = {
        "accuracy": float(accuracy_score(y_eval, preds)),
        "macro_f1": float(f1_score(y_eval, preds, average="macro")),
    }

    if hasattr(model, "predict_proba"):
        try:
            probs = model.predict_proba(X_eval)[:, 1]
            result["roc_auc"] = float(roc_auc_score(y_eval, probs))
        except Exception:
            result["roc_auc"] = np.nan

    if return_model:
        result["model"] = model
    return result
