"""Shared configuration for CLEAN-MAS V1."""

SEEDS = [11, 22, 33]
DEFAULT_TEST_SIZE = 0.20
DEFAULT_VALIDATION_SIZE = 0.25

ALLOWED_OPERATIONS = [
    "impute_missing",
    "standardize_category",
    "remove_duplicates",
    "cap_outliers",
    "flag_label_noise",
]

PROTECTED_ADULT_COLUMNS = ["sex", "race"]
CLEANMAS_ROW_ID = "__cleanmas_row_id"
METADATA_COLUMNS = [CLEANMAS_ROW_ID]
