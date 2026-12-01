"""Input validation helpers shared by the core modules.

Phase 1 covers experiment records. Dataset validation is added in Phase 2.
"""

from __future__ import annotations

import math
from typing import Any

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
