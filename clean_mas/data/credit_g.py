"""German Credit / credit-g dataset loader."""

from __future__ import annotations

import numpy as np
import pandas as pd


def load_credit_g() -> tuple[pd.DataFrame, pd.Series]:
    """Load OpenML credit-g and encode target as 1 for bad credit risk."""
    try:
        import openml

        dataset = openml.datasets.get_dataset(31)
        X, y, _, _ = dataset.get_data(
            target=dataset.default_target_attribute,
            dataset_format="dataframe",
        )
    except Exception:
        from sklearn.datasets import fetch_openml

        bunch = fetch_openml(data_id=31, as_frame=True)
        X = bunch.data.copy()
        y = bunch.target.copy()

    X = X.replace("?", np.nan)
    for col in X.select_dtypes(include=["object", "category"]).columns:
        X[col] = X[col].astype(str).str.strip().replace({"?": np.nan, "nan": np.nan})

    y = y.astype(str).str.strip()
    y = (y == "bad").astype(int)
    y.name = "bad_credit_risk"
    return X.reset_index(drop=True), y.reset_index(drop=True)

