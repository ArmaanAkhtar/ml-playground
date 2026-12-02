"""Algorithm registry and estimator construction.

Every algorithm the playground supports is described once here: its name,
explanation, intuition, key equation, tunable parameters and whether it needs
feature scaling. The UI builds its menus and controls from this registry, and
the trainer uses ``create_estimator`` to build the real scikit-learn model.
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

# Algorithms whose training time grows quickly with rows (measured: 15-20 s at 20,000 rows x 20 features)
SLOW_ON_LARGE_DATA = frozenset({"svm_classifier", "svr", "random_forest_classifier", "random_forest_regressor"})
LARGE_DATASET_ROWS = 5000


def _polynomial_regression(degree: int = 2, include_bias: bool = False) -> Pipeline:
    """Polynomial regression = polynomial feature expansion + ordinary least squares."""
    return Pipeline(
        [
            ("poly", PolynomialFeatures(degree=degree, include_bias=include_bias)),
            ("linear", LinearRegression()),
        ]
    )


@dataclass(frozen=True)
class ParamSpec:
    """One tunable hyperparameter and how the UI should present it.

    ``kind`` is "int", "float", "choice" or "bool". For ints, ``zero_means_none``
    lets a slider value of 0 stand for "no limit" (e.g. ``max_depth=None``).
    """

    name: str
    label: str
    kind: str
    default: Any
    help: str
    min: float | None = None
    max: float | None = None
    step: float | None = None
    options: tuple = ()
    log_scale: bool = False
    zero_means_none: bool = False

    def to_estimator(self, value: Any) -> Any:
        if self.zero_means_none and value == 0:
            return None
        if self.kind == "choice" and value == "None":
            return None
        return value


# Reusable parameter definitions
_C = ParamSpec("C", "Regularisation strength C", "float", 1.0,
               "Small C = simpler model that tolerates mistakes; large C = fits the training data more closely.",
               min=0.001, max=100.0, log_scale=True)
_MAX_DEPTH = ParamSpec("max_depth", "Maximum depth (0 = no limit)", "int", 0,
                       "How many questions a tree may ask in a row. Deep trees can memorise noise.",
                       min=0, max=30, step=1, zero_means_none=True)
_MIN_SPLIT = ParamSpec("min_samples_split", "Minimum samples to split", "int", 2,
                       "A node needs at least this many rows before it may split. Higher = smoother model.",
                       min=2, max=50, step=1)
_MIN_LEAF = ParamSpec("min_samples_leaf", "Minimum samples per leaf", "int", 1,
                      "Every final leaf must contain at least this many rows. Higher = less overfitting.",
                      min=1, max=30, step=1)
_N_ESTIMATORS = ParamSpec("n_estimators", "Number of trees", "int", 100,
                          "More trees give more stable predictions but train more slowly.",
                          min=10, max=500, step=10)
_KERNEL = ParamSpec("kernel", "Kernel", "choice", "rbf",
                    "How the model measures similarity. 'linear' draws straight boundaries; 'rbf' and 'poly' can curve.",
                    options=("linear", "rbf", "poly"))
_GAMMA = ParamSpec("gamma", "Kernel width (gamma)", "choice", "scale",
                   "How far one training point's influence reaches. 'scale' adapts to your data.",
                   options=("scale", "auto"))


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
    intuition: str = ""
    equation: str = ""          # LaTeX
    params: tuple[ParamSpec, ...] = ()
    needs_scaling: bool = False  # distance- or gradient-based models are sensitive to feature scale


ALGORITHMS: dict[str, AlgorithmSpec] = {
    spec.key: spec
    for spec in [
        # --- Classification ---
        AlgorithmSpec(
            "logistic_regression", "Logistic Regression", CLASSIFICATION,
            "Models the probability of each class with a linear function passed through a sigmoid/softmax.",
            LogisticRegression, {"C": 1.0, "max_iter": 1000}, accepts_random_state=True,
            intuition="It computes a weighted sum of the features, then squashes it into a probability between "
                      "0 and 1. The boundary where the probability is 50% is always a straight line (or flat "
                      "plane), so it cannot separate curved patterns without extra features.",
            equation=r"P(y=1 \mid x) = \sigma(w^\top x + b) = \frac{1}{1 + e^{-(w^\top x + b)}}",
            params=(
                _C,
                ParamSpec("class_weight", "Class weighting", "choice", "None",
                          "'balanced' gives rare classes more weight, which helps with imbalanced data.",
                          options=("None", "balanced")),
            ),
            needs_scaling=True,
        ),
        AlgorithmSpec(
            "knn_classifier", "K-Nearest Neighbors", CLASSIFICATION,
            "Predicts the majority class among the k closest training points.",
            KNeighborsClassifier, {"n_neighbors": 5},
            intuition="There is no real training step: the model remembers every training point. To classify a "
                      "new point it finds the k nearest ones and lets them vote. Small k follows every bump in the "
                      "data (overfitting); large k smooths everything out (underfitting).",
            equation=r"\hat{y} = \operatorname{mode}\{\, y_i : x_i \in N_k(x) \,\}",
            params=(
                ParamSpec("n_neighbors", "Number of neighbours k", "int", 5,
                          "How many nearby points vote. Try 1, then 30, and compare train vs test scores.",
                          min=1, max=50, step=1),
                ParamSpec("weights", "Vote weighting", "choice", "uniform",
                          "'distance' lets closer neighbours count more than distant ones.",
                          options=("uniform", "distance")),
                ParamSpec("p", "Distance (1 = Manhattan, 2 = Euclidean)", "choice", 2,
                          "Manhattan adds up differences along each axis; Euclidean is straight-line distance.",
                          options=(1, 2)),
            ),
            needs_scaling=True,
        ),
        AlgorithmSpec(
            "decision_tree_classifier", "Decision Tree Classifier", CLASSIFICATION,
            "Splits the feature space with a sequence of if/else rules learned from the data.",
            DecisionTreeClassifier, {"max_depth": None}, accepts_random_state=True,
            intuition="At each step the tree picks the single question (feature and threshold) that makes the "
                      "resulting groups as pure as possible. It keeps splitting until the groups are pure or a "
                      "limit is hit. Boundaries are made of straight, axis-aligned steps.",
            equation=r"\text{Gini}(S) = 1 - \sum_{k} p_k^2",
            params=(
                _MAX_DEPTH, _MIN_SPLIT,
                ParamSpec("criterion", "Split quality measure", "choice", "gini",
                          "How purity is measured. Gini and entropy usually give very similar trees.",
                          options=("gini", "entropy")),
            ),
        ),
        AlgorithmSpec(
            "random_forest_classifier", "Random Forest Classifier", CLASSIFICATION,
            "Averages many decision trees trained on random subsets of rows and features.",
            RandomForestClassifier, {"n_estimators": 100}, accepts_random_state=True,
            intuition="One deep tree overfits. Many deep trees, each trained on a random sample of rows and "
                      "allowed to look at a random subset of features, make different mistakes. Their vote "
                      "cancels much of that noise out.",
            equation=r"\hat{y} = \operatorname{mode}\{\, h_1(x), h_2(x), \dots, h_T(x) \,\}",
            params=(_N_ESTIMATORS, _MAX_DEPTH, _MIN_LEAF),
        ),
        AlgorithmSpec(
            "svm_classifier", "Support Vector Machine", CLASSIFICATION,
            "Finds the boundary with the widest margin between classes, optionally via a kernel.",
            SVC, {"C": 1.0, "kernel": "rbf"}, accepts_random_state=True,
            intuition="Among all boundaries that separate the classes, it picks the one with the widest empty "
                      "gap (margin) on both sides. Only the points touching that margin, the support vectors, "
                      "matter. A kernel lets it draw curved boundaries by comparing points in a richer space.",
            equation=r"\min_{w,b}\ \tfrac{1}{2}\lVert w \rVert^2 + C \sum_i \max\bigl(0,\ 1 - y_i(w^\top x_i + b)\bigr)",
            params=(_C, _KERNEL, _GAMMA),
            needs_scaling=True,
        ),
        AlgorithmSpec(
            "gaussian_nb", "Gaussian Naive Bayes", CLASSIFICATION,
            "Applies Bayes' rule assuming features are independent and normally distributed per class.",
            GaussianNB, {},
            intuition="For each class it learns the average and spread of every feature. A new point is "
                      "assigned to the class under which its feature values are most likely. 'Naive' means it "
                      "assumes the features do not influence each other, which is rarely true but often works.",
            equation=r"P(y \mid x) \propto P(y) \prod_{j} \mathcal{N}(x_j;\ \mu_{y,j},\ \sigma^2_{y,j})",
            params=(
                ParamSpec("var_smoothing", "Variance smoothing", "float", 1e-9,
                          "Adds a little variance to every feature for numerical stability.",
                          min=1e-12, max=1e-2, log_scale=True),
            ),
        ),
        # --- Regression ---
        AlgorithmSpec(
            "linear_regression", "Linear Regression", REGRESSION,
            "Fits a straight line (hyperplane) that minimises squared prediction error.",
            LinearRegression, {},
            intuition="It finds the weights that make the sum of squared vertical distances between the points "
                      "and the line as small as possible. Each weight says how much the prediction changes when "
                      "that feature goes up by one unit.",
            equation=r"\hat{y} = w^\top x + b, \qquad \min_{w,b} \sum_i (y_i - \hat{y}_i)^2",
            params=(
                ParamSpec("fit_intercept", "Fit an intercept", "bool", True,
                          "Allow the line to cross the y-axis anywhere, not only at zero.",
                          ),
            ),
        ),
        AlgorithmSpec(
            "polynomial_regression", "Polynomial Regression", REGRESSION,
            "Expands features into polynomial terms, then fits a linear model on them.",
            _polynomial_regression, {"degree": 2},
            intuition="It adds new features such as x², x³ and x₁·x₂, then fits an ordinary linear model on "
                      "them. The model is still linear in its weights, but the curve it draws can bend. High "
                      "degrees bend so much that they chase noise.",
            equation=r"\hat{y} = w_0 + w_1 x + w_2 x^2 + \dots + w_d x^d",
            params=(
                ParamSpec("degree", "Polynomial degree", "int", 2,
                          "1 is a straight line. Each step up allows one more bend in the curve.",
                          min=1, max=6, step=1),
            ),
            needs_scaling=True,
        ),
        AlgorithmSpec(
            "decision_tree_regressor", "Decision Tree Regressor", REGRESSION,
            "Predicts the mean target value of the leaf a sample falls into.",
            DecisionTreeRegressor, {"max_depth": None}, accepts_random_state=True,
            intuition="Like the classification tree, but each split is chosen to reduce the spread of the "
                      "target values, and each leaf predicts the average of its training rows. Predictions form "
                      "a staircase.",
            equation=r"\hat{y}(x) = \frac{1}{|L(x)|} \sum_{i \in L(x)} y_i",
            params=(_MAX_DEPTH, _MIN_SPLIT),
        ),
        AlgorithmSpec(
            "random_forest_regressor", "Random Forest Regressor", REGRESSION,
            "Averages predictions from many randomised regression trees.",
            RandomForestRegressor, {"n_estimators": 100}, accepts_random_state=True,
            intuition="Many regression trees, each trained on different random rows and features, are averaged. "
                      "Averaging smooths the staircase of a single tree and reduces overfitting.",
            equation=r"\hat{y}(x) = \frac{1}{T} \sum_{t=1}^{T} h_t(x)",
            params=(_N_ESTIMATORS, _MAX_DEPTH, _MIN_LEAF),
        ),
        AlgorithmSpec(
            "svr", "Support Vector Regression", REGRESSION,
            "Fits a function that keeps most points inside an error tube of width epsilon.",
            SVR, {"C": 1.0, "kernel": "rbf", "epsilon": 0.1},
            intuition="It draws a tube of width ε around its prediction and ignores errors inside the tube. Only "
                      "points outside it push the function around, which makes it robust to small noise.",
            equation=r"\min_{w,b}\ \tfrac{1}{2}\lVert w \rVert^2 + C \sum_i \max\bigl(0,\ |y_i - \hat{y}_i| - \varepsilon\bigr)",
            params=(
                _C, _KERNEL,
                ParamSpec("epsilon", "Tube width ε", "float", 0.1,
                          "Errors smaller than ε are ignored. Measured in the target's scaled units.",
                          min=0.0, max=5.0, step=0.05),
            ),
            needs_scaling=True,
        ),
        # --- Clustering ---
        AlgorithmSpec(
            "kmeans", "K-Means", CLUSTERING,
            "Partitions points into k groups by repeatedly moving cluster centres to their members' mean.",
            KMeans, {"n_clusters": 3, "n_init": 10}, accepts_random_state=True,
            intuition="Start with k random centres. Assign every point to its nearest centre, move each centre "
                      "to the average of its points, and repeat until nothing changes. It assumes clusters are "
                      "round blobs of similar size, and you must choose k yourself.",
            equation=r"\min_{C_1,\dots,C_k} \sum_{j=1}^{k} \sum_{x \in C_j} \lVert x - \mu_j \rVert^2",
            params=(
                ParamSpec("n_clusters", "Number of clusters k", "int", 3,
                          "How many groups to look for. Try several values and compare silhouette scores.",
                          min=2, max=10, step=1),
                ParamSpec("init", "Starting centres", "choice", "k-means++",
                          "'k-means++' spreads the first centres out, which usually gives better results "
                          "than purely random starts.", options=("k-means++", "random")),
            ),
            needs_scaling=True,
        ),
        AlgorithmSpec(
            "dbscan", "DBSCAN", CLUSTERING,
            "Groups densely packed points and labels isolated points as noise.",
            DBSCAN, {"eps": 0.5, "min_samples": 5},
            intuition="A point with at least m neighbours (the minimum-neighbours setting) within distance eps is "
                      "a 'core' point. Core "
                      "points that are close to each other form one cluster, and points that are not near any "
                      "core point are labelled noise. It finds the number of clusters by itself and handles "
                      "odd shapes, but one eps value must fit every cluster's density.",
            equation=r"x \text{ is a core point if } \bigl|\{\, y : \lVert x - y \rVert \le \varepsilon \,\}\bigr| \ge m",
            params=(
                ParamSpec("eps", "Neighbourhood radius eps", "float", 0.5,
                          "How close points must be to count as neighbours (in standardised units). Too small = "
                          "everything is noise; too large = everything merges into one cluster.",
                          min=0.05, max=3.0, step=0.05),
                ParamSpec("min_samples", "Minimum neighbours", "int", 5,
                          "How many neighbours a point needs to be a core point. Higher = stricter clusters, "
                          "more noise.", min=2, max=50, step=1),
            ),
            needs_scaling=True,
        ),
        AlgorithmSpec(
            "agglomerative", "Agglomerative Clustering", CLUSTERING,
            "Starts with every point as its own cluster and repeatedly merges the closest pair.",
            AgglomerativeClustering, {"n_clusters": 3, "linkage": "ward"},
            intuition="Every point starts as its own cluster. At each step the two closest clusters merge, until "
                      "only k remain. The linkage rule defines 'closest': 'ward' keeps clusters compact, while "
                      "'single' follows chains of nearby points and can trace long, thin shapes.",
            equation=r"\text{Ward: merge the pair } (A, B) \text{ that least increases } "
                     r"\sum_{j} \sum_{x \in C_j} \lVert x - \mu_j \rVert^2",
            params=(
                ParamSpec("n_clusters", "Number of clusters", "int", 3,
                          "How many groups to stop at.", min=2, max=10, step=1),
                ParamSpec("linkage", "Linkage rule", "choice", "ward",
                          "How the distance between two clusters is measured.",
                          options=("ward", "complete", "average", "single")),
            ),
            needs_scaling=True,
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


def default_ui_values(key: str) -> dict[str, Any]:
    """Default control values for an algorithm's tunable parameters."""
    return {p.name: p.default for p in get_algorithm(key).params}


def ui_to_params(key: str, values: dict[str, Any]) -> dict[str, Any]:
    """Convert control values (e.g. max_depth=0) into estimator arguments (max_depth=None)."""
    specs = {p.name: p for p in get_algorithm(key).params}
    return {name: specs[name].to_estimator(v) if name in specs else v for name, v in values.items()}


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
