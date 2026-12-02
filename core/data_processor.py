"""CSV loading, dataset profiling and preparation for modelling.

Design notes
------------
* Uploaded files are only ever *parsed* as text by pandas. Nothing is executed
  and nothing is written to disk.
* No data is removed silently. Every row or column that is excluded is counted
  and reported back to the caller with the reason.
* Missing feature values are **not** filled here. Filling them with a mean or
  median computed on the full dataset would leak test-set information into
  training, so imputation happens inside the model pipeline (Phase 3), fitted
  on the training split only. The user may instead choose to drop those rows.
"""

from __future__ import annotations

import csv
import io
import re
import warnings
from collections import Counter
from dataclasses import dataclass, field
from typing import Any

import pandas as pd

from core.model_factory import CLASSIFICATION, CLUSTERING, REGRESSION
from utils.validation import ERROR, INFO, WARNING, Issue, validate_rows, validate_target

MAX_UPLOAD_BYTES = 25 * 1024 * 1024
MAX_CATEGORY_LEVELS = 50
CLASSIFICATION_MAX_UNIQUE = 20

# Column kinds shown to the user
NUMERIC, BOOLEAN, CATEGORICAL, DATETIME, TEXT, EMPTY = (
    "numeric", "boolean", "categorical", "datetime", "text / identifier", "empty",
)
USABLE_KINDS = {NUMERIC, BOOLEAN, CATEGORICAL}

MISSING_IMPUTE = "impute"
MISSING_DROP_ROWS = "drop_rows"


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------
@dataclass
class LoadedCSV:
    data: pd.DataFrame
    encoding: str
    delimiter: str
    issues: list[Issue] = field(default_factory=list)


def _decode(raw: bytes) -> tuple[str, str]:
    for encoding in ("utf-8-sig", "cp1252", "latin-1"):
        try:
            return raw.decode(encoding), encoding
        except UnicodeDecodeError:
            continue
    raise ValueError("The file's text encoding could not be read. Save it as UTF-8 CSV and try again.")


def _detect_delimiter(sample: str) -> str:
    try:
        return csv.Sniffer().sniff(sample, delimiters=",;\t|").delimiter
    except csv.Error:
        return ","


def load_csv(raw: bytes, filename: str) -> LoadedCSV:
    """Parse uploaded CSV bytes into a DataFrame, or raise ValueError with a readable reason."""
    if not filename.lower().endswith(".csv"):
        raise ValueError("Only .csv files are supported. Export your spreadsheet as CSV first.")
    if len(raw) == 0:
        raise ValueError("The file is empty.")
    if len(raw) > MAX_UPLOAD_BYTES:
        raise ValueError(f"The file is larger than {MAX_UPLOAD_BYTES // (1024 * 1024)} MB.")
    if b"\x00" in raw[:8192]:
        raise ValueError("This looks like a binary file (for example .xlsx renamed to .csv), not a text CSV.")

    text, encoding = _decode(raw)
    delimiter = _detect_delimiter(text[:20_000])

    try:
        header = next(csv.reader(io.StringIO(text), delimiter=delimiter))
    except StopIteration:
        raise ValueError("The file has no header row.") from None

    try:
        data = pd.read_csv(io.StringIO(text), sep=delimiter, skipinitialspace=True)
    except (pd.errors.ParserError, pd.errors.EmptyDataError) as exc:
        raise ValueError(f"The CSV could not be parsed: {exc}") from None

    if data.shape[1] < 2 and delimiter == ",":
        raise ValueError("Only one column was found. Check that the file is comma, semicolon or tab separated.")
    if data.empty:
        raise ValueError("The file has a header but no data rows.")

    issues: list[Issue] = []
    data.columns = [str(c).strip() for c in data.columns]

    stripped_header = [h.strip() for h in header]
    duplicated_names = [name for name, n in Counter(stripped_header).items() if n > 1 and name]
    if duplicated_names:
        issues.append(Issue(WARNING, "Duplicate column names were found and renamed with a suffix "
                                     f"(.1, .2, ...): {', '.join(duplicated_names)}."))

    if encoding != "utf-8-sig":
        issues.append(Issue(INFO, f"The file was read using the {encoding} encoding."))
    return LoadedCSV(data=data, encoding=encoding, delimiter=delimiter, issues=issues)


# ---------------------------------------------------------------------------
# Profiling
# ---------------------------------------------------------------------------
def _looks_like_datetime(series: pd.Series) -> bool:
    sample = series.dropna().astype(str).head(200)
    if sample.empty or not sample.str.contains(r"\d").all():
        return False
    if not sample.str.contains(r"[-/:]").mean() > 0.9:
        return False
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        parsed = pd.to_datetime(sample, errors="coerce", format="mixed")
    return parsed.notna().mean() >= 0.9


def column_kind(series: pd.Series) -> str:
    if series.isna().all():
        return EMPTY
    if pd.api.types.is_bool_dtype(series):
        return BOOLEAN
    if pd.api.types.is_numeric_dtype(series):
        return NUMERIC
    if pd.api.types.is_datetime64_any_dtype(series):
        return DATETIME
    if _looks_like_datetime(series):
        return DATETIME
    n_unique = series.nunique(dropna=True)
    if n_unique > MAX_CATEGORY_LEVELS:
        return TEXT
    return CATEGORICAL


def profile_columns(data: pd.DataFrame) -> pd.DataFrame:
    """One row per column: kind, pandas dtype, missing values and distinct values."""
    rows = []
    n = len(data)
    for column in data.columns:
        series = data[column]
        missing = int(series.isna().sum())
        rows.append({
            "Column": column,
            "Kind": column_kind(series),
            "Data type": str(series.dtype),
            "Missing": missing,
            "Missing %": round(100 * missing / n, 1) if n else 0.0,
            "Distinct values": int(series.nunique(dropna=True)),
        })
    return pd.DataFrame(rows)


def find_identical_columns(data: pd.DataFrame) -> list[tuple[str, str]]:
    """Pairs of columns whose values are exactly the same (second one is redundant)."""
    pairs, seen = [], {}
    for column in data.columns:
        key = pd.util.hash_pandas_object(data[column], index=False).sum()
        for other in seen.get(key, []):
            if data[column].equals(data[other]):
                pairs.append((other, column))
                break
        seen.setdefault(key, []).append(column)
    return pairs


ID_NAME_PATTERN = r"(^id$|^id[_\s]|[_\s]id$|_id_|^index$|^unnamed)"


def is_identifier_like(series: pd.Series) -> bool:
    """Integer column that numbers the rows (a row id or an exported index).

    Tolerates a few duplicated rows, which are common in real exports: the column
    must be (almost) all distinct values AND either be named like an id or form a
    consecutive run of integers.
    """
    s = series.dropna()
    if len(s) <= 20 or not pd.api.types.is_integer_dtype(s) or pd.api.types.is_bool_dtype(s):
        return False
    n_unique = s.nunique()
    if n_unique / len(s) < 0.95:
        return False
    named_like_id = re.search(ID_NAME_PATTERN, str(series.name).strip().lower()) is not None
    consecutive = int(s.max()) - int(s.min()) + 1 == n_unique
    return named_like_id or consecutive


def dataset_quality_issues(data: pd.DataFrame) -> list[Issue]:
    issues: list[Issue] = []
    total_missing = int(data.isna().sum().sum())
    if total_missing:
        cols = int((data.isna().sum() > 0).sum())
        issues.append(Issue(WARNING, f"{total_missing} missing value(s) across {cols} column(s). "
                                     "Choose how to handle them below."))
    dup_rows = int(data.duplicated().sum())
    if dup_rows:
        issues.append(Issue(WARNING, f"{dup_rows} duplicate row(s). Copies can land in both the training and "
                                     "test sets, which makes test scores look better than they really are."))
    for first, second in find_identical_columns(data):
        issues.append(Issue(WARNING, f"Columns '{first}' and '{second}' contain identical values. "
                                     "Only one of them adds information.", second))
    return issues


# ---------------------------------------------------------------------------
# Target and feature selection
# ---------------------------------------------------------------------------
def infer_problem_type(series: pd.Series) -> str:
    """Suggest classification or regression from what the target column looks like."""
    s = series.dropna()
    if s.empty:
        return CLASSIFICATION
    if not pd.api.types.is_numeric_dtype(s) or pd.api.types.is_bool_dtype(s):
        return CLASSIFICATION
    is_whole = bool((s % 1 == 0).all())
    if is_whole and s.nunique() <= CLASSIFICATION_MAX_UNIQUE:
        return CLASSIFICATION
    return REGRESSION


def default_features(data: pd.DataFrame, target: str | None) -> tuple[list[str], dict[str, str]]:
    """Columns to pre-select as features, plus the reason each other column is left out.

    Excluded columns stay visible to the user with their reason; the user can still
    add identifier-like or constant columns back manually.
    """
    selected, excluded = [], {}
    for column in data.columns:
        if column == target:
            continue
        series = data[column]
        kind = column_kind(series)
        if kind not in USABLE_KINDS:
            excluded[column] = f"{kind} column, which models cannot use directly"
        elif series.nunique(dropna=True) <= 1:
            excluded[column] = "has a single constant value, so it carries no information"
        elif is_identifier_like(series):
            excluded[column] = "looks like a row identifier (a distinct whole number on almost every row)"
        else:
            selected.append(column)
    return selected, excluded


def unusable_features(data: pd.DataFrame, features: list[str]) -> dict[str, str]:
    """Selected columns that cannot be used at all (text, dates, empty)."""
    bad = {}
    for column in features:
        kind = column_kind(data[column])
        if kind not in USABLE_KINDS:
            bad[column] = kind
    return bad


# ---------------------------------------------------------------------------
# Preparation
# ---------------------------------------------------------------------------
@dataclass
class PreparedDataset:
    data: pd.DataFrame
    target: str | None
    features: list[str]
    problem_type: str
    missing_strategy: str
    removed_missing_target: int = 0
    removed_missing_features: int = 0
    removed_duplicates: int = 0
    issues: list[Issue] = field(default_factory=list)

    @property
    def is_valid(self) -> bool:
        return not any(i.severity == ERROR for i in self.issues)

    @property
    def numeric_features(self) -> list[str]:
        return [c for c in self.features if column_kind(self.data[c]) in (NUMERIC, BOOLEAN)]

    @property
    def categorical_features(self) -> list[str]:
        return [c for c in self.features if column_kind(self.data[c]) == CATEGORICAL]


def prepare_dataset(
    data: pd.DataFrame,
    target: str | None,
    features: list[str],
    problem_type: str,
    missing_strategy: str = MISSING_IMPUTE,
    remove_duplicates: bool = False,
) -> PreparedDataset:
    """Apply the user's explicit choices and validate the result.

    Returns a PreparedDataset whose ``issues`` explain every change; check
    ``is_valid`` before training.
    """
    issues: list[Issue] = []
    if problem_type not in (CLASSIFICATION, REGRESSION, CLUSTERING):
        raise ValueError(f"Unknown problem type '{problem_type}'.")
    if missing_strategy not in (MISSING_IMPUTE, MISSING_DROP_ROWS):
        raise ValueError(f"Unknown missing-value strategy '{missing_strategy}'.")

    if problem_type == CLUSTERING:
        target = None
    elif not target:
        issues.append(Issue(ERROR, "Select a target column for supervised learning."))

    features = list(dict.fromkeys(features))  # keep order, drop repeats
    if target in features:
        features.remove(target)
        issues.append(Issue(INFO, "The target column was removed from the features; a model must not see "
                                  "the answer it is trying to predict."))
    missing_cols = [c for c in features if c not in data.columns]
    if missing_cols:
        issues.append(Issue(ERROR, f"Unknown feature column(s): {', '.join(missing_cols)}."))
        features = [c for c in features if c in data.columns]
    if not features:
        issues.append(Issue(ERROR, "Select at least one feature column."))
    for column, kind in unusable_features(data, features).items():
        issues.append(Issue(ERROR, f"'{column}' is a {kind} column and cannot be used as a feature. "
                                   "Remove it from the selection.", column))

    if any(i.severity == ERROR for i in issues):
        return PreparedDataset(data.iloc[0:0], target, features, problem_type, missing_strategy, issues=issues)

    if target:
        issues.extend(validate_target(data, target, problem_type))
        if any(i.severity == ERROR for i in issues):
            return PreparedDataset(data.iloc[0:0], target, features, problem_type, missing_strategy, issues=issues)

    columns = features + ([target] if target else [])
    prepared = data[columns].copy()

    removed_target = 0
    if target:
        mask = prepared[target].isna()
        removed_target = int(mask.sum())
        prepared = prepared[~mask]

    removed_features = 0
    feature_missing = int(prepared[features].isna().sum().sum())
    if missing_strategy == MISSING_DROP_ROWS:
        mask = prepared[features].isna().any(axis=1)
        removed_features = int(mask.sum())
        prepared = prepared[~mask]
        if removed_features:
            issues.append(Issue(INFO, f"Removed {removed_features} row(s) with missing feature values, "
                                      "as you chose."))
    elif feature_missing:
        issues.append(Issue(INFO, f"{feature_missing} missing feature value(s) will be filled during training "
                                  "(median for numbers, most frequent value for categories), learned from the "
                                  "training split only."))

    removed_dups = 0
    if remove_duplicates:
        before = len(prepared)
        prepared = prepared.drop_duplicates()
        removed_dups = before - len(prepared)
        if removed_dups:
            issues.append(Issue(INFO, f"Removed {removed_dups} duplicate row(s), as you chose."))

    prepared = prepared.reset_index(drop=True)
    issues.extend(validate_rows(len(prepared)))
    if target and problem_type == CLASSIFICATION and len(prepared):
        # class checks again, after rows were removed
        issues.extend(i for i in validate_target(prepared, target, problem_type) if i.severity == ERROR)

    return PreparedDataset(
        data=prepared, target=target, features=features, problem_type=problem_type,
        missing_strategy=missing_strategy, removed_missing_target=removed_target,
        removed_missing_features=removed_features, removed_duplicates=removed_dups, issues=issues,
    )


def dataset_meta(prepared: PreparedDataset, name: str, source: str, extra: dict[str, Any] | None = None) -> dict:
    """Summary stored in session state and shown on the Overview page."""
    return {
        "name": name,
        "source": source,
        "rows": len(prepared.data),
        "columns": prepared.data.shape[1],
        "problem_type": prepared.problem_type,
        "target": prepared.target,
        "features": prepared.features,
        "numeric_features": prepared.numeric_features,
        "categorical_features": prepared.categorical_features,
        "missing_strategy": prepared.missing_strategy,
        "removed_rows": {
            "missing_target": prepared.removed_missing_target,
            "missing_features": prepared.removed_missing_features,
            "duplicates": prepared.removed_duplicates,
        },
        **(extra or {}),
    }
