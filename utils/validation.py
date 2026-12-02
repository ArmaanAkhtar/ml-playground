"""Input validation helpers shared by the core modules."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import pandas as pd

MAX_EXPERIMENT_NAME_LENGTH = 100


def validate_experiment_name(name: Any) -> str:
    """Return a cleaned experiment name or raise ValueError."""
    if not isinstance(name, str):
        raise ValueError("Experiment name must be text.")
    cleaned = name.strip()
    if not cleaned:
        raise ValueError("Experiment name cannot be empty.")
    if len(cleaned) > MAX_EXPERIMENT_NAME_LENGTH:
        raise ValueError(f"Experiment name must be at most {MAX_EXPERIMENT_NAME_LENGTH} characters.")
    return cleaned


def validate_metrics(metrics: Any) -> dict[str, float]:
    """Metrics must be a non-empty mapping of names to finite numbers."""
    if not isinstance(metrics, dict) or not metrics:
        raise ValueError("Metrics must be a non-empty dictionary.")
    cleaned: dict[str, float] = {}
    for key, value in metrics.items():
        if not isinstance(key, str) or not key:
            raise ValueError("Metric names must be non-empty text.")
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"Metric '{key}' must be a number.")
        if not math.isfinite(value):
            raise ValueError(f"Metric '{key}' must be a finite number.")
        cleaned[key] = float(value)
    return cleaned


# ---------------------------------------------------------------------------
# Dataset validation (Phase 2)
# ---------------------------------------------------------------------------
ERROR, WARNING, INFO = "error", "warning", "info"

MIN_TRAINING_ROWS = 20
MAX_CLASSIFICATION_CLASSES = 50
IMBALANCE_THRESHOLD = 0.10  # smallest class below 10% of rows


@dataclass(frozen=True)
class Issue:
    """One finding about a dataset. Errors block training; warnings and info do not."""

    severity: str
    message: str
    column: str | None = None


def has_errors(issues: list[Issue]) -> bool:
    return any(issue.severity == ERROR for issue in issues)


def validate_target(data: pd.DataFrame, target: str, problem_type: str) -> list[Issue]:
    """Check that a target column can be used for the chosen problem type."""
    issues: list[Issue] = []
    if target not in data.columns:
        return [Issue(ERROR, f"Target column '{target}' does not exist.", target)]

    series = data[target]
    missing = int(series.isna().sum())
    present = series.dropna()
    if present.empty:
        return [Issue(ERROR, "The target column is completely empty.", target)]
    if missing:
        issues.append(Issue(
            WARNING,
            f"{missing} row(s) have no target value. A model cannot learn from them, so they will be "
            "removed before training (the count is shown in the summary).",
            target,
        ))

    if problem_type == "regression":
        if not pd.api.types.is_numeric_dtype(series) or pd.api.types.is_bool_dtype(series):
            issues.append(Issue(ERROR, "Regression needs a numeric target. Choose classification, or another "
                                       "target column.", target))
        elif present.nunique() < 2:
            issues.append(Issue(ERROR, "The target has a single value, so there is nothing to predict.", target))
        elif present.nunique() <= 10:
            issues.append(Issue(INFO, f"The target only has {present.nunique()} distinct values. "
                                      "Classification may suit it better.", target))
        return issues

    # classification
    counts = present.value_counts()
    if len(counts) < 2:
        issues.append(Issue(ERROR, "The target has only one class. Classification needs at least two.", target))
        return issues
    if len(counts) > MAX_CLASSIFICATION_CLASSES:
        issues.append(Issue(ERROR, f"The target has {len(counts)} classes. That is too many for classification "
                                   f"here (limit {MAX_CLASSIFICATION_CLASSES}). If it is a measurement, use "
                                   "regression.", target))
        return issues
    tiny = counts[counts < 2]
    if not tiny.empty:
        issues.append(Issue(WARNING, f"{len(tiny)} class(es) have a single example "
                                     f"({', '.join(map(str, tiny.index[:5]))}). A stratified train/test split "
                                     "needs at least 2 per class, so these rows may cause training to fail.", target))
    share = counts.min() / counts.sum()
    if share < IMBALANCE_THRESHOLD:
        issues.append(Issue(WARNING, f"Classes are imbalanced: the smallest class is {share:.1%} of rows. "
                                     "Accuracy can look good while the rare class is ignored, so check "
                                     "precision, recall and F1 too.", target))
    return issues


def validate_rows(n_rows: int) -> list[Issue]:
    if n_rows < MIN_TRAINING_ROWS:
        return [Issue(ERROR, f"Only {n_rows} usable row(s) remain. At least {MIN_TRAINING_ROWS} are needed to "
                             "split into training and test sets meaningfully.")]
    if n_rows < 100:
        return [Issue(INFO, f"{n_rows} rows is a small dataset. Test scores will vary a lot between random splits.")]
    return []
