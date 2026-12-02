"""Compare several algorithms under identical conditions.

Supervised comparison protocol
------------------------------
1. One train/test split, shared by every algorithm.
2. Cross-validation on the *training* rows gives each algorithm a validation score.
   Models are ranked on this score.
3. Each algorithm is then fitted on all training rows and scored once on the test
   rows. The test score is a final, independent check; it is never used to choose
   between models, so the test set is not "used up" by repeated comparisons.

Clustering has no labels to hold back, so every algorithm runs on all rows and is
compared with internal quality scores.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import KFold, StratifiedKFold

from core.evaluator import METRIC_INFO, evaluate_classification, evaluate_regression
from core.model_factory import CLASSIFICATION, CLUSTERING, REGRESSION, default_ui_values, get_algorithm, ui_to_params
from core.model_trainer import (
    _input_width, _scores, build_pipeline, check_settings_fit_data, split_data, train_clustering,
)

CV_FOLD_OPTIONS = (0, 3, 5, 10)  # 0 = no cross-validation


@dataclass
class ModelScores:
    algorithm_key: str
    test: dict[str, float | None] = field(default_factory=dict)
    validation_mean: dict[str, float | None] = field(default_factory=dict)
    validation_std: dict[str, float | None] = field(default_factory=dict)
    training_seconds: float = 0.0
    error: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def name(self) -> str:
        return get_algorithm(self.algorithm_key).name


@dataclass
class ComparisonResult:
    problem_type: str
    scores: list[ModelScores]
    cv_folds: int
    test_size: float | None
    random_state: int
    train_rows: int
    test_rows: int
    notes: list[str] = field(default_factory=list)

    @property
    def successful(self) -> list[ModelScores]:
        return [s for s in self.scores if s.error is None]

    def ranking_source(self) -> str:
        """Which scores rank the models: 'validation', 'test' (no CV) or 'all rows' (clustering)."""
        if self.problem_type == CLUSTERING:
            return "all rows"
        return "validation" if self.cv_folds else "test"

    def ranked(self, metric: str) -> list[ModelScores]:
        """Successful models ordered best-first by ``metric`` (models without a value go last)."""
        info = METRIC_INFO[metric]
        source = self.ranking_source()

        def value(s: ModelScores):
            v = s.validation_mean.get(metric) if source == "validation" else s.test.get(metric)
            if v is None:
                return (1, 0.0)
            return (0, -v if info.higher_is_better else v)

        return sorted(self.successful, key=value)

    def best(self, metric: str) -> ModelScores | None:
        ranked = self.ranked(metric)
        if not ranked:
            return None
        top = ranked[0]
        source = self.ranking_source()
        v = top.validation_mean.get(metric) if source == "validation" else top.test.get(metric)
        return top if v is not None else None

    def ranking_value(self, scores: ModelScores, metric: str) -> float | None:
        if self.ranking_source() == "validation":
            return scores.validation_mean.get(metric)
        return scores.test.get(metric)

    def tied_best(self, metric: str, tolerance: float = 1e-9) -> list[ModelScores]:
        """All models sharing the best score (more than one means there is no single winner)."""
        best = self.best(metric)
        if best is None:
            return []
        top = self.ranking_value(best, metric)
        return [s for s in self.successful
                if (v := self.ranking_value(s, metric)) is not None and abs(v - top) <= tolerance]

    def to_frame(self) -> pd.DataFrame:
        """Flat table for display and CSV export."""
        rows = []
        for s in self.scores:
            row: dict[str, Any] = {"Algorithm": s.name}
            for key, value in s.validation_mean.items():
                row[f"Validation {METRIC_INFO[key].label} (mean)"] = value
                row[f"Validation {METRIC_INFO[key].label} (std)"] = s.validation_std.get(key)
            prefix = "" if self.problem_type == CLUSTERING else "Test "
            for key, value in s.test.items():
                row[f"{prefix}{METRIC_INFO[key].label}"] = value
            row.update(s.extra)
            row["Training time (s)"] = round(s.training_seconds, 4)
            row["Error"] = s.error or ""
            rows.append(row)
        return pd.DataFrame(rows)


def _evaluate(problem_type: str, pipeline, X, y, labels=None):
    pred = pipeline.predict(X)
    if problem_type == CLASSIFICATION:
        return evaluate_classification(y, pred, labels if labels is not None else list(pipeline.classes_),
                                       _scores(pipeline, X))
    return evaluate_regression(y, pred)


def _cv_splitter(problem_type: str, y_train: pd.Series, folds: int, random_state: int):
    """Stratified folds for classification; fewer folds when the smallest class is too small."""
    if problem_type == CLASSIFICATION:
        smallest = int(y_train.value_counts().min())
        usable = min(folds, smallest)
        if usable < 2:
            return None, ("Cross-validation was skipped because a class has fewer than 2 training rows. "
                          "Models are ranked on the test set instead.")
        note = None
        if usable < folds:
            note = (f"Cross-validation used {usable} folds instead of {folds}, because the smallest class has only "
                    f"{smallest} training rows.")
        return StratifiedKFold(usable, shuffle=True, random_state=random_state), note
    usable = min(folds, len(y_train) // 2)
    if usable < 2:
        return None, "Cross-validation was skipped because the training set is too small."
    return KFold(usable, shuffle=True, random_state=random_state), None


def _mean_std(evaluations) -> tuple[dict, dict]:
    keys = evaluations[0].metrics.keys()
    mean, std = {}, {}
    for key in keys:
        values = [e.metrics[key] for e in evaluations if e.metrics[key] is not None]
        mean[key] = float(np.mean(values)) if values else None
        std[key] = float(np.std(values)) if len(values) > 1 else (0.0 if values else None)
    return mean, std


def compare_supervised(
    data: pd.DataFrame,
    target: str,
    numeric_features: list[str],
    categorical_features: list[str],
    problem_type: str,
    algorithm_keys: list[str],
    test_size: float = 0.25,
    random_state: int = 42,
    cv_folds: int = 5,
) -> ComparisonResult:
    if problem_type not in (CLASSIFICATION, REGRESSION):
        raise ValueError("Use compare_clustering for clustering.")
    if not algorithm_keys:
        raise ValueError("Select at least one algorithm.")
    if cv_folds not in CV_FOLD_OPTIONS:
        raise ValueError(f"Cross-validation folds must be one of {CV_FOLD_OPTIONS}.")
    for key in algorithm_keys:
        if get_algorithm(key).problem_type != problem_type:
            raise ValueError(f"{get_algorithm(key).name} is not a {problem_type} algorithm.")

    features = numeric_features + categorical_features
    rows = data.dropna(subset=[target])
    X, y = rows[features], rows[target]
    if problem_type == REGRESSION:
        y = y.astype(float)
    X_train, X_test, y_train, y_test, stratified, split_note = split_data(X, y, problem_type, test_size,
                                                                          random_state)
    notes = [split_note] if split_note else []
    notes.append(f"Every algorithm used the same {len(X_train):,} training rows and {len(X_test):,} test rows "
                 f"({'stratified' if stratified else 'random'} split, seed {random_state}), the same preprocessing "
                 "and its default settings.")

    splitter = None
    used_folds = 0
    if cv_folds:
        splitter, cv_note = _cv_splitter(problem_type, y_train, cv_folds, random_state)
        if cv_note:
            notes.append(cv_note)
        if splitter is not None:
            used_folds = splitter.get_n_splits()

    all_labels = sorted(y_train.unique().tolist(), key=str) if problem_type == CLASSIFICATION else None
    results: list[ModelScores] = []
    for key in algorithm_keys:
        params = ui_to_params(key, default_ui_values(key))
        scores = ModelScores(key)
        try:
            check_settings_fit_data(key, params, _input_width(numeric_features, categorical_features, X_train),
                                    len(X_train) - len(X_train) // max(used_folds, 2) if used_folds else len(X_train))
            base = build_pipeline(key, numeric_features, categorical_features, params, random_state)
            if splitter is not None:
                fold_evals = []
                for train_idx, val_idx in splitter.split(X_train, y_train):
                    fold_model = clone(base).fit(X_train.iloc[train_idx], y_train.iloc[train_idx])
                    labels = list(fold_model.classes_) if problem_type == CLASSIFICATION else None
                    fold_evals.append(_evaluate(problem_type, fold_model, X_train.iloc[val_idx],
                                                y_train.iloc[val_idx], labels))
                scores.validation_mean, scores.validation_std = _mean_std(fold_evals)

            model = clone(base)
            start = time.perf_counter()
            model.fit(X_train, y_train)
            scores.training_seconds = time.perf_counter() - start
            scores.test = _evaluate(problem_type, model, X_test, y_test).metrics
        except ValueError as exc:
            scores.error = str(exc)
        results.append(scores)

    if all_labels is not None and len(all_labels) > 2:
        notes.append("Precision, recall and F1 are macro-averaged across classes.")
    return ComparisonResult(problem_type, results, used_folds, test_size, random_state, len(X_train), len(X_test),
                            notes)


def compare_clustering(
    data: pd.DataFrame,
    numeric_features: list[str],
    categorical_features: list[str],
    algorithm_keys: list[str],
    random_state: int = 42,
    true_labels: pd.Series | None = None,
) -> ComparisonResult:
    if not algorithm_keys:
        raise ValueError("Select at least one algorithm.")
    results = []
    for key in algorithm_keys:
        if get_algorithm(key).problem_type != CLUSTERING:
            raise ValueError(f"{get_algorithm(key).name} is not a clustering algorithm.")
        scores = ModelScores(key)
        try:
            r = train_clustering(data, numeric_features, categorical_features, key,
                                 ui_to_params(key, default_ui_values(key)), random_state, true_labels)
            scores.test = dict(r.evaluation.metrics)
            scores.training_seconds = r.training_seconds
            scores.extra = {"Clusters found": r.evaluation.n_clusters, "Noise points": r.evaluation.n_noise}
        except ValueError as exc:
            scores.error = str(exc)
        results.append(scores)
    notes = [f"Every algorithm grouped the same {len(data):,} rows with the same preprocessing and its default "
             "settings. Clustering has no test set, so scores describe how well-formed the groups are, not how "
             "correct they are."]
    return ComparisonResult(CLUSTERING, results, 0, None, random_state, len(data), 0, notes)
