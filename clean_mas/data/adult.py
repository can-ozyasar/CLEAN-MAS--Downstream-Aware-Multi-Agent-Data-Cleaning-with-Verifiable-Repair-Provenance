"""Adult / Census Income dataset loader."""

from __future__ import annotations

import numpy as np
import pandas as pd


def load_adult() -> tuple[pd.DataFrame, pd.Series]:
    """Load Adult dataset and return normalized features/target.

    Target is encoded as 1 for income >50K and 0 otherwise.
    Missing markers "?" are converted to NaN.
    """
    try:
        from ucimlrepo import fetch_ucirepo

        adult = fetch_ucirepo(id=2)
        X = adult.data.features.copy()
        y_df = adult.data.targets.copy()
        y = y_df[y_df.columns[0]].copy()
    except Exception:
        # Kaggle/open notebook fallback if ucimlrepo is unavailable.
        from sklearn.datasets import fetch_openml

        adult = fetch_openml("adult", version=2, as_frame=True)
        frame = adult.frame.copy()
        target_col = "class" if "class" in frame.columns else adult.target.name
        y = frame[target_col].copy()
        X = frame.drop(columns=[target_col]).copy()

    X = X.replace("?", np.nan)
    for col in X.select_dtypes(include=["object", "category"]).columns:
        X[col] = X[col].astype(str).str.strip().replace({"?": np.nan, "nan": np.nan})

    y = y.astype(str).str.strip()
    y = y.replace({"<=50K.": "<=50K", ">50K.": ">50K"})
    y = (y == ">50K").astype(int)
    y.name = "income_gt_50k"

    X = X.reset_index(drop=True)
    y = y.reset_index(drop=True)
    return X, y

