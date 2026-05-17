"""Train/validation/test split helpers."""

from __future__ import annotations

import pandas as pd
from sklearn.model_selection import train_test_split

from clean_mas.config import DEFAULT_TEST_SIZE, DEFAULT_VALIDATION_SIZE


def make_train_validation_test_split(
    X: pd.DataFrame,
    y: pd.Series,
    seed: int,
    test_size: float = DEFAULT_TEST_SIZE,
    validation_size: float = DEFAULT_VALIDATION_SIZE,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, pd.Series]:
    """Split into train_repair, validation, test.

    validation_size is relative to the temporary train split. With defaults:
    20% test, then 25% of the remaining 80% as validation, producing 60/20/20.
    """
    X_train_full, X_test, y_train_full, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=seed,
        stratify=y,
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_full,
        y_train_full,
        test_size=validation_size,
        random_state=seed,
        stratify=y_train_full,
    )
    return (
        X_train.reset_index(drop=True),
        X_val.reset_index(drop=True),
        X_test.reset_index(drop=True),
        y_train.reset_index(drop=True),
        y_val.reset_index(drop=True),
        y_test.reset_index(drop=True),
    )
