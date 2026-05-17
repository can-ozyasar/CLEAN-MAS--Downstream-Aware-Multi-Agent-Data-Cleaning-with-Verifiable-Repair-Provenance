"""Internal metadata helpers.

Metadata columns are used for audit and metric alignment. They must never be
treated as ML features or candidate cleaning targets.
"""

from __future__ import annotations

import pandas as pd

from clean_mas.config import CLEANMAS_ROW_ID, METADATA_COLUMNS


def add_cleanmas_row_id(X: pd.DataFrame, start: int = 0) -> pd.DataFrame:
    X_new = X.copy().reset_index(drop=True)
    X_new[CLEANMAS_ROW_ID] = range(start, start + len(X_new))
    return X_new


def is_metadata_column(column: str) -> bool:
    return column in METADATA_COLUMNS or column.startswith("__cleanmas_")


def feature_columns(X: pd.DataFrame) -> list[str]:
    return [col for col in X.columns if not is_metadata_column(col)]


def drop_metadata_columns(X: pd.DataFrame) -> pd.DataFrame:
    return X[[col for col in X.columns if not is_metadata_column(col)]].copy()
