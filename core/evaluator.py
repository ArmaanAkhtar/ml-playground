"""Evaluation metrics with plain-English explanations.

All functions take true values and predictions and return plain dicts, so the
results can be displayed, compared and saved without any UI code.
Metrics that cannot be computed for a given test set are returned as ``None``
together with a note explaining why, instead of a misleading number.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, adjusted_rand_score, confusion_matrix, davies_bouldin_score, f1_score, mean_absolute_error,
    mean_squared_error, precision_score, r2_score, recall_score, roc_auc_score, silhouette_score,
)

SILHOUETTE_SAMPLE_LIMIT = 5000  # silhouette is O(n²); larger datasets are scored on a fixed random sample


@dataclass(frozen=True)
class MetricInfo:
    key: str
    label: str
    higher_is_better: bool
    definition: str
    value_range: str


METRIC_INFO: dict[str, MetricInfo] = {
    m.key: m
    for m in [
        MetricInfo("accuracy", "Accuracy", True,
                   "The share of test rows the model classified correctly.", "0 to 1"),
        MetricInfo("precision", "Precision", True,
                   "Of the rows the model put in a class, how many really belonged there. "
                   "Low precision = many false alarms.", "0 to 1"),
        MetricInfo("recall", "Recall", True,
                   "Of the rows that really belong to a class, how many the model found. "
                   "Low recall = many missed cases.", "0 to 1"),
        MetricInfo("f1", "F1-score", True,
                   "The balance (harmonic mean) of precision and recall. Useful when classes are imbalanced.",
                   "0 to 1"),
        MetricInfo("roc_auc", "ROC-AUC", True,
                   "How well the model ranks positive rows above negative ones across every threshold. "
                   "0.5 is random guessing, 1.0 is perfect.", "0 to 1"),
        MetricInfo("mae", "MAE", False,
                   "Mean Absolute Error: the average size of a prediction error, in the target's own units.",
                   "0 upward"),
        MetricInfo("mse", "MSE", False,
                   "Mean Squared Error: the average squared error. Large mistakes count much more than small ones.",
                   "0 upward"),
        MetricInfo("rmse", "RMSE", False,
                   "Root Mean Squared Error: the square root of MSE, back in the target's units. Punishes big "
                   "errors more than MAE does.", "0 upward"),
        MetricInfo("r2", "R²", True,
                   "How much of the target's variation the model explains. 1 is perfect, 0 is no better than "
                   "always predicting the average, and negative is worse than that.", "below 0 up to 1"),
        MetricInfo("silhouette", "Silhouette score", True,
                   "How much closer each point is to its own cluster than to the next nearest cluster. Near 1 = "
                   "tight, well-separated clusters; near 0 = overlapping clusters; negative = points look "
                   "assigned to the wrong cluster.", "-1 to 1"),
        MetricInfo("davies_bouldin", "Davies-Bouldin index", False,
                   "The average similarity between each cluster and its most similar neighbour, comparing "
                   "spread with distance. Lower means more compact, better-separated clusters.", "0 upward"),
        MetricInfo("adjusted_rand", "Adjusted Rand index", True,
                   "How well the clusters match the dataset's known labels, corrected for chance. 1 = identical "
                   "grouping, 0 = no better than random. Only available when the data has labels.",
                   "about -0.5 to 1"),
    ]
}

PRIMARY_METRIC = {"classification": "f1", "regression": "r2", "clustering": "silhouette"}


@dataclass
class Evaluation:
    metrics: dict[str, float | None]
    notes: list[str] = field(default_factory=list)
    confusion: np.ndarray | None = None
    labels: list[Any] = field(default_factory=list)
    averaging: str | None = None
    positive_label: Any = None
    n_clusters: int | None = None   # clustering only
    n_noise: int = 0                # clustering only (DBSCAN)

    def finite_metrics(self) -> dict[str, float]:
        """Metrics that have a value (for saving)."""
        return {k: float(v) for k, v in self.metrics.items() if v is not None}


def _ovr_auc(y_true: np.ndarray, scores: np.ndarray, labels: list[Any]) -> float | None:
    """Macro one-vs-rest AUC, computed class by class (works with probabilities or decision scores)."""
    aucs = []
    for i, label in enumerate(labels):
        positives = y_true == label
        if positives.all() or not positives.any():
            continue
        aucs.append(roc_auc_score(positives, scores[:, i]))
    return float(np.mean(aucs)) if aucs else None


def evaluate_classification(y_true, y_pred, labels: list[Any], scores: np.ndarray | None = None) -> Evaluation:
    """Classification metrics.

    ``labels`` are all classes the model knows (from ``model.classes_``), so the
    confusion matrix keeps a row for a class even if it is missing from the test set.
    ``scores`` are probabilities or decision scores: shape (n,) for binary, (n, k) otherwise.
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    labels = list(labels)
    notes: list[str] = []
    binary = len(labels) == 2

    if binary:
        positive = labels[1]
        averaging = "binary"
        kwargs = {"average": "binary", "pos_label": positive}
        notes.append(f"Precision, recall and F1 treat '{positive}' as the positive class.")
    else:
        positive = None
        averaging = "macro"
        kwargs = {"average": "macro", "labels": labels}
        notes.append("Precision, recall and F1 are macro-averaged: computed per class, then averaged, so every "
                     "class counts equally regardless of its size.")

    metrics: dict[str, float | None] = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0, **kwargs)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0, **kwargs)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0, **kwargs)),
        "roc_auc": None,
    }

    predicted = set(np.unique(y_pred))
    if len(predicted) == 1:
        notes.append(f"The model predicted only one class ('{next(iter(predicted))}') for every test row. "
                     "Accuracy can still look acceptable, but the model has not learned to tell classes apart.")
    elif len(predicted) < len(labels):
        missing = [str(c) for c in labels if c not in predicted]
        notes.append(f"The model never predicted: {', '.join(missing)}. Their precision counts as 0.")

    if scores is None:
        notes.append("ROC-AUC is not available because this model gives no scores.")
    elif len(np.unique(y_true)) < 2:
        notes.append("ROC-AUC cannot be computed because the test set contains only one class.")
    elif binary:
        binary_scores = scores if scores.ndim == 1 else scores[:, 1]
        metrics["roc_auc"] = float(roc_auc_score(y_true == positive, binary_scores))
    else:
        metrics["roc_auc"] = _ovr_auc(y_true, scores, labels)
        if metrics["roc_auc"] is not None:
            notes.append("ROC-AUC is the average of one-vs-rest AUCs over the classes present in the test set.")

    cm = confusion_matrix(y_true, y_pred, labels=labels)
    return Evaluation(metrics, notes, cm, labels, averaging, positive)


def evaluate_regression(y_true, y_pred) -> Evaluation:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    notes: list[str] = []
    mse = float(mean_squared_error(y_true, y_pred))
    metrics: dict[str, float | None] = {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "mse": mse,
        "rmse": float(np.sqrt(mse)),
        "r2": None,
    }
    if len(y_true) < 2:
        notes.append("R² needs at least two test rows.")
    elif np.allclose(y_true, y_true[0]):
        notes.append("R² is undefined because every test row has the same target value.")
    else:
        metrics["r2"] = float(r2_score(y_true, y_pred))
        if metrics["r2"] < 0:
            notes.append("R² is negative: the model does worse than simply predicting the average every time.")
    return Evaluation(metrics, notes)


def overfitting_note(train_value: float | None, test_value: float | None, metric: str) -> str | None:
    """Plain-English comparison of a training score with the test score."""
    if train_value is None or test_value is None:
        return None
    info = METRIC_INFO[metric]
    gap = train_value - test_value if info.higher_is_better else test_value - train_value
    if metric in ("f1", "accuracy", "r2"):
        if gap > 0.15:
            return (f"Training {info.label} ({train_value:.3f}) is much higher than test {info.label} "
                    f"({test_value:.3f}). The model may be memorising the training data (overfitting). Try a "
                    "simpler setting.")
        if train_value < 0.6 and test_value < 0.6:
            return (f"Both training and test {info.label} are low. The model may be too simple for this data "
                    "(underfitting).")
        return f"Training and test {info.label} are close, so the model generalises reasonably to new data."
    return None


def evaluate_clustering(X: np.ndarray, labels, true_labels=None, random_state: int = 42) -> Evaluation:
    """Internal cluster quality (silhouette, Davies-Bouldin) plus agreement with known labels if given.

    ``X`` must be the preprocessed (scaled) feature matrix the algorithm actually saw.
    DBSCAN noise points (label -1) are excluded from silhouette and Davies-Bouldin,
    because they do not belong to any cluster.
    """
    labels = np.asarray(labels)
    notes: list[str] = []
    noise = labels == -1
    n_noise = int(noise.sum())
    cluster_ids = sorted(set(labels[~noise]))
    n_clusters = len(cluster_ids)
    metrics: dict[str, float | None] = {"silhouette": None, "davies_bouldin": None}

    if n_noise:
        notes.append(f"{n_noise} point(s) ({n_noise / len(labels):.0%}) were labelled as noise and do not belong "
                     "to any cluster. They are left out of the silhouette and Davies-Bouldin scores.")
    clustered = ~noise
    n_clustered = int(clustered.sum())
    if n_clusters < 2:
        notes.append(f"Only {n_clusters} cluster was found. Quality scores need at least two clusters, so try "
                     "different settings (for DBSCAN, usually a smaller eps or fewer minimum neighbours).")
    elif n_clusters >= n_clustered:
        notes.append("Almost every point is its own cluster, so quality scores are not meaningful.")
    else:
        sample = None
        if n_clustered > SILHOUETTE_SAMPLE_LIMIT:
            sample = SILHOUETTE_SAMPLE_LIMIT
            notes.append(f"The silhouette score was computed on a random sample of {sample:,} points to keep it fast.")
        metrics["silhouette"] = float(silhouette_score(X[clustered], labels[clustered], sample_size=sample,
                                                       random_state=random_state))
        metrics["davies_bouldin"] = float(davies_bouldin_score(X[clustered], labels[clustered]))

    if true_labels is not None:
        true_labels = np.asarray(true_labels)
        known = ~pd.isna(true_labels)
        metrics["adjusted_rand"] = float(adjusted_rand_score(true_labels[known], labels[known]))
        notes.append("The adjusted Rand index compares the clusters with the dataset's target column. Clustering "
                     "never sees that column; this is only a check of whether the natural groups match it.")

    return Evaluation(metrics, notes, labels=cluster_ids, n_clusters=n_clusters, n_noise=n_noise)
