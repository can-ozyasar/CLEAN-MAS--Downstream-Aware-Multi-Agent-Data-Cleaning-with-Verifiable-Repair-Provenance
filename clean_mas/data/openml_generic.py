"""Generic OpenML classification loader for V2 expansion."""

from __future__ import annotations

import numpy as np
import pandas as pd


def load_openml_classification(
    data_id: int,
    positive_class: str | None = None,
) -> tuple[pd.DataFrame, pd.Series]:
    """Load an OpenML dataset and encode target for classification.

    If positive_class is provided and the target is binary, that class becomes 1.
    Otherwise labels are encoded as categorical integer codes.
    """
    try:
        import openml

        dataset = openml.datasets.get_dataset(data_id)
        X, y, _, _ = dataset.get_data(
            target=dataset.default_target_attribute,
            dataset_format="dataframe",
        )
    except Exception:
        from sklearn.datasets import fetch_openml

        bunch = fetch_openml(data_id=data_id, as_frame=True)
        X = bunch.data.copy()
        y = bunch.target.copy()

    X = X.replace("?", np.nan)
    for col in X.select_dtypes(include=["object", "category"]).columns:
        X[col] = X[col].astype(str).str.strip().replace({"?": np.nan, "nan": np.nan})

    y = y.astype(str).str.strip()
    if positive_class is not None:
        y_encoded = (y == positive_class).astype(int)
    else:
        codes, _ = pd.factorize(y)
        y_encoded = pd.Series(codes, name="target")
    y_encoded.name = "target"
    return X.reset_index(drop=True), y_encoded.reset_index(drop=True)

