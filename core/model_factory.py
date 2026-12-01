"""Algorithm registry and estimator construction.

Every algorithm the playground supports is described once here. The UI reads
this registry to build menus and the Overview counts, and later phases use
``create_estimator`` to build the real scikit-learn model that gets trained.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

from sklearn.base import BaseEstimator
from sklearn.cluster import DBSCAN, AgglomerativeClustering, KMeans
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures
from sklearn.svm import SVC, SVR
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

CLASSIFICATION = "classification"
REGRESSION = "regression"
CLUSTERING = "clustering"
PROBLEM_TYPES = (CLASSIFICATION, REGRESSION, CLUSTERING)


def _polynomial_regression(degree: int = 2, include_bias: bool = False) -> Pipeline:
    """Polynomial regression = polynomial feature expansion + ordinary least squares."""
    return Pipeline(
        [
            ("poly", PolynomialFeatures(degree=degree, include_bias=include_bias)),
            ("linear", LinearRegression()),
        ]
    )


@dataclass(frozen=True)
class AlgorithmSpec:
    """Static description of one algorithm."""

    key: str
    name: str
    problem_type: str
    summary: str
    builder: Callable[..., BaseEstimator]
    default_params: dict[str, Any] = field(default_factory=dict)
    accepts_random_state: bool = False


ALGORITHMS: dict[str, AlgorithmSpec] = {
    spec.key: spec
    for spec in [
        # --- Classification ---
        AlgorithmSpec(
            "logistic_regression", "Logistic Regression", CLASSIFICATION,
            "Models the probability of each class with a linear function passed through a sigmoid/softmax.",
            LogisticRegression, {"C": 1.0, "max_iter": 1000}, accepts_random_state=True,
        ),
        AlgorithmSpec(
            "knn_classifier", "K-Nearest Neighbors", CLASSIFICATION,
            "Predicts the majority class among the k closest training points.",
            KNeighborsClassifier, {"n_neighbors": 5},
        ),
        AlgorithmSpec(
            "decision_tree_classifier", "Decision Tree Classifier", CLASSIFICATION,
            "Splits the feature space with a sequence of if/else rules learned from the data.",
            DecisionTreeClassifier, {"max_depth": None}, accepts_random_state=True,
        ),
        AlgorithmSpec(
            "random_forest_classifier", "Random Forest Classifier", CLASSIFICATION,
            "Averages many decision trees trained on random subsets of rows and features.",
            RandomForestClassifier, {"n_estimators": 100}, accepts_random_state=True,
        ),
        AlgorithmSpec(
            "svm_classifier", "Support Vector Machine", CLASSIFICATION,
            "Finds the boundary with the widest margin between classes, optionally via a kernel.",
            SVC, {"C": 1.0, "kernel": "rbf"}, accepts_random_state=True,
        ),
        AlgorithmSpec(
            "gaussian_nb", "Gaussian Naive Bayes", CLASSIFICATION,
            "Applies Bayes' rule assuming features are independent and normally distributed per class.",
            GaussianNB, {},
        ),
        # --- Regression ---
        AlgorithmSpec(
            "linear_regression", "Linear Regression", REGRESSION,
            "Fits a straight line (hyperplane) that minimises squared prediction error.",
            LinearRegression, {},
        ),
        AlgorithmSpec(
            "polynomial_regression", "Polynomial Regression", REGRESSION,
            "Expands features into polynomial terms, then fits a linear model on them.",
            _polynomial_regression, {"degree": 2},
        ),
        AlgorithmSpec(
            "decision_tree_regressor", "Decision Tree Regressor", REGRESSION,
            "Predicts the mean target value of the leaf a sample falls into.",
            DecisionTreeRegressor, {"max_depth": None}, accepts_random_state=True,
        ),
        AlgorithmSpec(
            "random_forest_regressor", "Random Forest Regressor", REGRESSION,
            "Averages predictions from many randomised regression trees.",
            RandomForestRegressor, {"n_estimators": 100}, accepts_random_state=True,
        ),
        AlgorithmSpec(
            "svr", "Support Vector Regression", REGRESSION,
            "Fits a function that keeps most points inside an error tube of width epsilon.",
            SVR, {"C": 1.0, "kernel": "rbf", "epsilon": 0.1},
        ),
        # --- Clustering ---
        AlgorithmSpec(
            "kmeans", "K-Means", CLUSTERING,
            "Partitions points into k groups by repeatedly moving cluster centres to their members' mean.",
            KMeans, {"n_clusters": 3, "n_init": 10}, accepts_random_state=True,
        ),
        AlgorithmSpec(
            "dbscan", "DBSCAN", CLUSTERING,
            "Groups densely packed points and labels isolated points as noise.",
            DBSCAN, {"eps": 0.5, "min_samples": 5},
        ),
        AlgorithmSpec(
            "agglomerative", "Agglomerative Clustering", CLUSTERING,
            "Starts with every point as its own cluster and repeatedly merges the closest pair.",
            AgglomerativeClustering, {"n_clusters": 3, "linkage": "ward"},
        ),
    ]
}


def list_algorithms(problem_type: str | None = None) -> list[AlgorithmSpec]:
    """Return all algorithms, optionally filtered to one problem type."""
    if problem_type is not None and problem_type not in PROBLEM_TYPES:
        raise ValueError(f"Unknown problem type '{problem_type}'. Expected one of {PROBLEM_TYPES}.")
    return [s for s in ALGORITHMS.values() if problem_type is None or s.problem_type == problem_type]


def get_algorithm(key: str) -> AlgorithmSpec:
    try:
        return ALGORITHMS[key]
    except KeyError:
        raise ValueError(f"Unknown algorithm '{key}'.") from None


def count_by_problem_type() -> dict[str, int]:
    return {pt: len(list_algorithms(pt)) for pt in PROBLEM_TYPES}


def create_estimator(key: str, params: dict[str, Any] | None = None, random_state: int | None = 42) -> BaseEstimator:
    """Build an unfitted estimator from its registry key.

    User-supplied ``params`` override the defaults. ``random_state`` is applied
    only to algorithms that accept it, so results are reproducible.
    """
    spec = get_algorithm(key)
    merged = {**spec.default_params, **(params or {})}
    if spec.accepts_random_state and random_state is not None:
        merged.setdefault("random_state", random_state)
    try:
        return spec.builder(**merged)
    except TypeError as exc:
        raise ValueError(f"Invalid parameters for {spec.name}: {exc}") from exc
