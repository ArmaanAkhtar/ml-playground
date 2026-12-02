"""Synthetic dataset generation.

Every generator returns a ``GeneratedDataset``: a DataFrame whose feature
columns are named ``feature_1 .. feature_n`` and whose label column is
``target``, plus the settings that produced it (for reproducibility).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from sklearn.datasets import make_blobs, make_circles, make_moons, make_regression

from core.model_factory import CLASSIFICATION, REGRESSION

TARGET_COLUMN = "target"

MIN_SAMPLES = 20
MAX_SAMPLES = 20_000
MAX_FEATURES = 20
MAX_CLASSES = 8  # matches the 8-colour categorical palette used in charts


@dataclass(frozen=True)
class GeneratorSpec:
    key: str
    name: str
    problem_type: str
    description: str
    supports_n_features: bool
    supports_n_classes: bool
    noise_label: str
    noise_range: tuple[float, float]
    default_noise: float


GENERATORS: dict[str, GeneratorSpec] = {
    spec.key: spec
    for spec in [
        GeneratorSpec(
            "blobs", "Blobs", CLASSIFICATION,
            "Round clusters of points around random centres. Easy to separate when the spread is small.",
            supports_n_features=True, supports_n_classes=True,
            noise_label="Cluster spread (standard deviation)", noise_range=(0.1, 5.0), default_noise=1.0,
        ),
        GeneratorSpec(
            "moons", "Moons", CLASSIFICATION,
            "Two interleaving half-circles. A straight line cannot separate them, so it tests non-linear models.",
            supports_n_features=False, supports_n_classes=False,
            noise_label="Noise (standard deviation)", noise_range=(0.0, 0.5), default_noise=0.2,
        ),
        GeneratorSpec(
            "circles", "Circles", CLASSIFICATION,
            "A small circle inside a larger one. Linear models fail here; kernels and trees succeed.",
            supports_n_features=False, supports_n_classes=False,
            noise_label="Noise (standard deviation)", noise_range=(0.0, 0.5), default_noise=0.1,
        ),
        GeneratorSpec(
            "linear_regression", "Linear regression", REGRESSION,
            "A target that is a weighted sum of the features plus random noise.",
            supports_n_features=True, supports_n_classes=False,
            noise_label="Noise (standard deviation)", noise_range=(0.0, 100.0), default_noise=10.0,
        ),
        GeneratorSpec(
            "nonlinear_regression", "Nonlinear regression", REGRESSION,
            "A curved relationship (sine wave plus a quadratic term). Straight lines underfit it.",
            supports_n_features=True, supports_n_classes=False,
            noise_label="Noise (standard deviation)", noise_range=(0.0, 2.0), default_noise=0.3,
        ),
    ]
}


@dataclass
class GeneratedDataset:
    data: pd.DataFrame
    problem_type: str
    name: str
    settings: dict[str, Any] = field(default_factory=dict)

    @property
    def feature_columns(self) -> list[str]:
        return [c for c in self.data.columns if c != TARGET_COLUMN]


def _check_int(value: Any, name: str, low: int, high: int) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be a whole number.")
    if not low <= value <= high:
        raise ValueError(f"{name} must be between {low} and {high}.")
    return int(value)


def _feature_frame(X: np.ndarray, y: np.ndarray) -> pd.DataFrame:
    columns = [f"feature_{i + 1}" for i in range(X.shape[1])]
    frame = pd.DataFrame(X, columns=columns)
    frame[TARGET_COLUMN] = y
    return frame


def generate_dataset(
    key: str,
    n_samples: int = 300,
    n_features: int = 2,
    n_classes: int = 3,
    noise: float | None = None,
    random_state: int = 42,
) -> GeneratedDataset:
    """Generate a synthetic dataset. Parameters a generator does not support are ignored."""
    if key not in GENERATORS:
        raise ValueError(f"Unknown dataset type '{key}'.")
    spec = GENERATORS[key]

    n_samples = _check_int(n_samples, "Number of samples", MIN_SAMPLES, MAX_SAMPLES)
    random_state = _check_int(random_state, "Random seed", 0, 2**32 - 1)
    if spec.supports_n_features:
        min_features = 1 if spec.problem_type == REGRESSION else 2
        n_features = _check_int(n_features, "Number of features", min_features, MAX_FEATURES)
    else:
        n_features = 2
    if spec.supports_n_classes:
        n_classes = _check_int(n_classes, "Number of classes", 2, MAX_CLASSES)
        if n_samples < n_classes * 5:
            raise ValueError("Use at least 5 samples per class.")
    else:
        n_classes = 2 if spec.problem_type == CLASSIFICATION else 0

    noise = spec.default_noise if noise is None else float(noise)
    low, high = spec.noise_range
    if not low <= noise <= high:
        raise ValueError(f"{spec.noise_label} must be between {low} and {high}.")

    if key == "blobs":
        X, y = make_blobs(n_samples=n_samples, n_features=n_features, centers=n_classes,
                          cluster_std=noise, random_state=random_state)
    elif key == "moons":
        X, y = make_moons(n_samples=n_samples, noise=noise, random_state=random_state)
    elif key == "circles":
        X, y = make_circles(n_samples=n_samples, noise=noise, factor=0.5, random_state=random_state)
    elif key == "linear_regression":
        X, y = make_regression(n_samples=n_samples, n_features=n_features,
                               n_informative=n_features, noise=noise, random_state=random_state)
    else:  # nonlinear_regression
        rng = np.random.default_rng(random_state)
        X = rng.uniform(-3, 3, size=(n_samples, n_features))
        y = np.sin(X[:, 0]) * 2 + 0.5 * X[:, 0] ** 2
        if n_features > 1:
            y = y + 0.8 * np.cos(X[:, 1])
        y = y + rng.normal(scale=noise, size=n_samples)

    data = _feature_frame(np.round(X, 6), y)
    if spec.problem_type == CLASSIFICATION:
        data[TARGET_COLUMN] = data[TARGET_COLUMN].astype(int)
    else:
        data[TARGET_COLUMN] = data[TARGET_COLUMN].round(6)

    settings = {
        "generator": key,
        "n_samples": n_samples,
        "n_features": n_features,
        "noise": noise,
        "random_state": random_state,
    }
    if spec.problem_type == CLASSIFICATION:
        settings["n_classes"] = n_classes
    return GeneratedDataset(data=data, problem_type=spec.problem_type, name=f"{spec.name} (synthetic)",
                            settings=settings)
