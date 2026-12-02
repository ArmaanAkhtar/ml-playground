"""Supervised model training with leakage-safe preprocessing.

Order of operations (this order is what prevents data leakage):
1. Split the rows into training and test sets.
2. Build a Pipeline: imputation, scaling and one-hot encoding, then the model.
3. Fit the whole pipeline on the training rows only.
4. Predict and score on the test rows, which the pipeline has never seen.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from core.evaluator import Evaluation, evaluate_classification, evaluate_regression
from core.model_factory import CLASSIFICATION, REGRESSION, create_estimator, get_algorithm

MIN_TEST_SIZE, MAX_TEST_SIZE = 0.1, 0.5


@dataclass
class TrainingResult:
    algorithm_key: str
    problem_type: str
    pipeline: Pipeline
    params: dict[str, Any]
    test_size: float
    random_state: int
    stratified: bool
    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series
    y_pred: np.ndarray
    train_evaluation: Evaluation
    test_evaluation: Evaluation
    training_seconds: float
    scores: np.ndarray | None = None   # test-set probabilities or decision scores (classification)
    notes: list[str] = field(default_factory=list)

    @property
    def algorithm_name(self) -> str:
        return get_algorithm(self.algorithm_key).name

    @property
    def classes(self) -> list[Any]:
        return list(self.pipeline.classes_) if self.problem_type == CLASSIFICATION else []


def build_preprocessor(numeric: list[str], categorical: list[str], scale: bool) -> ColumnTransformer:
    """Imputation (+ optional scaling) for numbers; imputation + one-hot encoding for categories."""
    numeric_steps: list[tuple[str, Any]] = [("impute", SimpleImputer(strategy="median"))]
    if scale:
        numeric_steps.append(("scale", StandardScaler()))
    transformers = []
    if numeric:
        transformers.append(("numeric", Pipeline(numeric_steps), numeric))
    if categorical:
        transformers.append(("categorical", Pipeline([
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]), categorical))
    return ColumnTransformer(transformers, remainder="drop", verbose_feature_names_out=False)


def build_pipeline(algorithm_key: str, numeric: list[str], categorical: list[str],
                   params: dict[str, Any] | None = None, random_state: int = 42) -> Pipeline:
    spec = get_algorithm(algorithm_key)
    return Pipeline([
        ("preprocess", build_preprocessor(numeric, categorical, scale=spec.needs_scaling)),
        ("model", create_estimator(algorithm_key, params, random_state=random_state)),
    ])


def can_stratify(y: pd.Series, test_size: float) -> tuple[bool, str | None]:
    counts = y.value_counts()
    n_test = int(np.ceil(len(y) * test_size))
    if counts.min() < 2:
        return False, "Stratified splitting was not possible because a class has only one row; a random split was used."
    if n_test < len(counts) or len(y) - n_test < len(counts):
        return False, "The dataset is too small to keep every class in both sets; a random split was used."
    return True, None


def split_data(X: pd.DataFrame, y: pd.Series, problem_type: str, test_size: float, random_state: int):
    """Train/test split, stratified for classification when the class counts allow it."""
    note = None
    stratify = None
    if problem_type == CLASSIFICATION:
        ok, note = can_stratify(y, test_size)
        stratify = y if ok else None
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=stratify
    )
    return X_train, X_test, y_train, y_test, stratify is not None, note


def _scores(pipeline: Pipeline, X: pd.DataFrame) -> np.ndarray | None:
    model = pipeline.named_steps["model"]
    if hasattr(model, "predict_proba"):
        return pipeline.predict_proba(X)
    if hasattr(model, "decision_function"):
        return pipeline.decision_function(X)
    return None


def train_model(
    data: pd.DataFrame,
    target: str,
    numeric_features: list[str],
    categorical_features: list[str],
    problem_type: str,
    algorithm_key: str,
    params: dict[str, Any] | None = None,
    test_size: float = 0.25,
    random_state: int = 42,
) -> TrainingResult:
    """Split, fit on the training rows only, and evaluate on both sets."""
    if problem_type not in (CLASSIFICATION, REGRESSION):
        raise ValueError("train_model handles classification and regression only.")
    spec = get_algorithm(algorithm_key)
    if spec.problem_type != problem_type:
        raise ValueError(f"{spec.name} is a {spec.problem_type} algorithm, not {problem_type}.")
    if not MIN_TEST_SIZE <= test_size <= MAX_TEST_SIZE:
        raise ValueError(f"Test size must be between {MIN_TEST_SIZE:.0%} and {MAX_TEST_SIZE:.0%}.")
    features = numeric_features + categorical_features
    if not features:
        raise ValueError("At least one feature is required.")
    if target not in data.columns or any(f not in data.columns for f in features):
        raise ValueError("The dataset does not contain the selected target or features. Reload it in Dataset Studio.")

    rows = data.dropna(subset=[target])
    X, y = rows[features], rows[target]
    if problem_type == REGRESSION:
        y = y.astype(float)

    X_train, X_test, y_train, y_test, stratified, split_note = split_data(X, y, problem_type, test_size, random_state)
    notes = [split_note] if split_note else []
    if problem_type == CLASSIFICATION and y_train.nunique() < 2:
        raise ValueError("The training set contains only one class, so there is nothing to learn. "
                         "Use more data or a different split.")

    pipeline = build_pipeline(algorithm_key, numeric_features, categorical_features, params, random_state)
    start = time.perf_counter()
    try:
        pipeline.fit(X_train, y_train)
    except ValueError as exc:
        raise ValueError(f"{spec.name} could not be trained with these settings: {exc}") from exc
    seconds = time.perf_counter() - start

    y_pred = pipeline.predict(X_test)
    train_pred = pipeline.predict(X_train)
    scores = None
    if problem_type == CLASSIFICATION:
        labels = list(pipeline.classes_)
        scores = _scores(pipeline, X_test)
        train_scores = _scores(pipeline, X_train)
        test_eval = evaluate_classification(y_test, y_pred, labels, scores)
        train_eval = evaluate_classification(y_train, train_pred, labels, train_scores)
    else:
        test_eval = evaluate_regression(y_test, y_pred)
        train_eval = evaluate_regression(y_train, train_pred)

    if spec.needs_scaling:
        notes.append(f"{spec.name} is sensitive to feature scale, so numeric features were standardised "
                     "(mean 0, standard deviation 1) using statistics from the training set only.")
    if categorical_features:
        notes.append(f"Categorical features were one-hot encoded: {', '.join(categorical_features)}.")
    if X_train.isna().any().any() or X_test.isna().any().any():
        notes.append("Missing feature values were filled with the training set's median (numbers) or most "
                     "frequent value (categories).")

    return TrainingResult(
        algorithm_key=algorithm_key, problem_type=problem_type, pipeline=pipeline, params=dict(params or {}),
        test_size=test_size, random_state=random_state, stratified=stratified,
        X_train=X_train, X_test=X_test, y_train=y_train, y_test=y_test, y_pred=y_pred,
        train_evaluation=train_eval, test_evaluation=test_eval, training_seconds=seconds,
        scores=scores, notes=notes,
    )
