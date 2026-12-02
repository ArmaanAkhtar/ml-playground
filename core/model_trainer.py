"""Supervised model training with leakage-safe preprocessing.

Order of operations (this order is what prevents data leakage):
1. Split the rows into training and test sets.
2. Build a Pipeline: imputation, scaling and one-hot encoding, then the model.
3. Fit the whole pipeline on the training rows only.
4. Predict and score on the test rows, which the pipeline has never seen.
"""

from __future__ import annotations

import math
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

from core.evaluator import Evaluation, evaluate_classification, evaluate_clustering, evaluate_regression
from core.model_factory import CLASSIFICATION, CLUSTERING, REGRESSION, create_estimator, get_algorithm

MIN_TEST_SIZE, MAX_TEST_SIZE = 0.1, 0.5
# Polynomial expansion creates comb(p + d, d) - 1 columns; beyond this the model is huge and slow.
MAX_POLYNOMIAL_TERMS = 2000
# Agglomerative clustering stores all pairwise distances: memory grows with rows².
MAX_ROWS_AGGLOMERATIVE = 5000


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


def check_settings_fit_data(algorithm_key: str, params: dict[str, Any], n_features_in: int, n_train_rows: int) -> None:
    """Catch settings that cannot work for this data before training, with a readable explanation."""
    if algorithm_key == "knn_classifier" and params.get("n_neighbors", 5) > n_train_rows:
        raise ValueError(f"k = {params.get('n_neighbors')} neighbours is more than the {n_train_rows} training rows. "
                         "Choose a smaller k or use more data.")
    if algorithm_key == "polynomial_regression":
        degree = params.get("degree", 2)
        terms = math.comb(n_features_in + degree, degree) - 1
        if terms > MAX_POLYNOMIAL_TERMS:
            raise ValueError(f"Degree {degree} with {n_features_in} input columns would create {terms:,} polynomial "
                             f"terms (limit {MAX_POLYNOMIAL_TERMS:,}). Lower the degree or use fewer features.")


def _input_width(numeric: list[str], categorical: list[str], X: pd.DataFrame) -> int:
    """Number of columns the model sees after one-hot encoding."""
    return len(numeric) + sum(X[c].nunique(dropna=True) for c in categorical)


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

    check_settings_fit_data(algorithm_key, params or {}, _input_width(numeric_features, categorical_features, X_train),
                            len(X_train))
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


# ---------------------------------------------------------------------------
# Clustering
# ---------------------------------------------------------------------------
@dataclass
class ClusteringResult:
    algorithm_key: str
    pipeline: Pipeline
    params: dict[str, Any]
    random_state: int
    X: pd.DataFrame                 # features in original units
    X_model: np.ndarray             # the preprocessed matrix the algorithm saw
    labels: np.ndarray              # cluster id per row (-1 = noise for DBSCAN)
    evaluation: Evaluation
    training_seconds: float
    notes: list[str] = field(default_factory=list)
    problem_type: str = CLUSTERING

    @property
    def algorithm_name(self) -> str:
        return get_algorithm(self.algorithm_key).name


def train_clustering(
    data: pd.DataFrame,
    numeric_features: list[str],
    categorical_features: list[str],
    algorithm_key: str,
    params: dict[str, Any] | None = None,
    random_state: int = 42,
    true_labels: pd.Series | None = None,
) -> ClusteringResult:
    """Fit a clustering algorithm on all rows.

    Clustering has no correct answers to hold back, so there is no train/test split:
    the algorithm groups every row, and quality is judged by how compact and
    separated the groups are.
    """
    spec = get_algorithm(algorithm_key)
    if spec.problem_type != CLUSTERING:
        raise ValueError(f"{spec.name} is not a clustering algorithm.")
    features = numeric_features + categorical_features
    if not features:
        raise ValueError("At least one feature is required.")
    if any(f not in data.columns for f in features):
        raise ValueError("The dataset does not contain the selected features. Reload it in Dataset Studio.")
    if algorithm_key == "agglomerative" and len(data) > MAX_ROWS_AGGLOMERATIVE:
        raise ValueError(f"Agglomerative clustering compares every pair of rows, so it is limited to "
                         f"{MAX_ROWS_AGGLOMERATIVE:,} rows here (this dataset has {len(data):,}). Use K-Means or "
                         "DBSCAN, or generate a smaller dataset.")
    params = dict(params or {})
    n_clusters = params.get("n_clusters")
    if n_clusters is not None and n_clusters >= len(data):
        raise ValueError("The number of clusters must be smaller than the number of rows.")

    X = data[features]
    pipeline = build_pipeline(algorithm_key, numeric_features, categorical_features, params, random_state)
    preprocess = pipeline.named_steps["preprocess"]
    start = time.perf_counter()
    X_model = preprocess.fit_transform(X)
    labels = pipeline.named_steps["model"].fit_predict(X_model)
    seconds = time.perf_counter() - start

    evaluation = evaluate_clustering(np.asarray(X_model, dtype=float), labels,
                                     true_labels.to_numpy() if true_labels is not None else None, random_state)
    notes = ["Clustering uses every row. There is no test set because there are no correct answers to check "
             "against."]
    if spec.needs_scaling:
        notes.append("Numeric features were standardised first, so a feature measured in large units cannot "
                     "dominate the distance calculations.")
    if categorical_features:
        notes.append(f"Categorical features were one-hot encoded: {', '.join(categorical_features)}.")
    if X.isna().any().any():
        notes.append("Missing feature values were filled with the median (numbers) or most frequent value "
                     "(categories).")
    return ClusteringResult(algorithm_key, pipeline, params, random_state, X, np.asarray(X_model, dtype=float),
                            np.asarray(labels), evaluation, seconds, notes)


# ---------------------------------------------------------------------------
# Two-dimensional views of supervised models
# ---------------------------------------------------------------------------
@dataclass
class BoundaryModel:
    """The model used to draw a 2D decision boundary, and whether it is the real model."""

    pipeline: Pipeline
    x_feature: str
    y_feature: str
    is_full_model: bool
    test_accuracy: float


def boundary_model(result: TrainingResult, x_feature: str, y_feature: str) -> BoundaryModel:
    """Model whose decision boundary can be drawn on the (x_feature, y_feature) plane.

    If the trained model uses exactly these two numeric features, its real boundary is
    returned. Otherwise a separate copy of the same algorithm and settings is trained on
    the same training rows using only these two features, and flagged as such, because
    the full model's boundary lives in more dimensions than a flat chart can show.
    """
    if result.problem_type != CLASSIFICATION:
        raise ValueError("Decision boundaries apply to classification models only.")
    if x_feature == y_feature:
        raise ValueError("Choose two different features.")
    used = list(result.X_train.columns)
    if sorted(used) == sorted([x_feature, y_feature]):
        pipeline = result.pipeline
        accuracy = result.test_evaluation.metrics["accuracy"]
        return BoundaryModel(pipeline, x_feature, y_feature, True, accuracy)

    pair = [x_feature, y_feature]
    pipeline = build_pipeline(result.algorithm_key, pair, [], result.params, result.random_state)
    pipeline.fit(result.X_train[pair], result.y_train)
    accuracy = float((pipeline.predict(result.X_test[pair]) == np.asarray(result.y_test)).mean())
    return BoundaryModel(pipeline, x_feature, y_feature, False, accuracy)


def fit_curve(result: TrainingResult, feature: str, n_points: int = 200) -> tuple[pd.DataFrame, bool]:
    """Model predictions as one numeric feature varies.

    Returns (curve, is_exact). With a single feature the curve is the model's exact fit.
    With several, every other feature is held at its typical training value (median or
    most frequent), so the curve is a one-dimensional slice of the model, not the whole model.
    """
    if result.problem_type != REGRESSION:
        raise ValueError("Fit curves apply to regression models only.")
    X_train = result.X_train
    if feature not in X_train.columns or not pd.api.types.is_numeric_dtype(X_train[feature]):
        raise ValueError("Choose a numeric feature used by the model.")
    values = X_train[feature].dropna()
    grid = np.linspace(values.min(), values.max(), n_points)
    typical = {}
    for column in X_train.columns:
        if column == feature:
            continue
        col = X_train[column]
        typical[column] = col.median() if pd.api.types.is_numeric_dtype(col) else col.mode(dropna=True).iloc[0]
    frame = pd.DataFrame({feature: grid, **{c: [v] * n_points for c, v in typical.items()}})[list(X_train.columns)]
    curve = pd.DataFrame({feature: grid, "prediction": result.pipeline.predict(frame)})
    return curve, len(X_train.columns) == 1
