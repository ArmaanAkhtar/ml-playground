"""Small, fast experiments behind the Learning Center's interactive demos.

Every number shown in a demo comes from a real model trained here, never from
a hand-drawn illustration.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import KFold, StratifiedKFold, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

from core.data_generator import generate_dataset
from core.model_trainer import build_pipeline

MAX_DEGREE = 15


# ---------------------------------------------------------------------------
# Overfitting / bias-variance
# ---------------------------------------------------------------------------
@dataclass
class OverfittingDemo:
    x_train: np.ndarray
    y_train: np.ndarray
    x_test: np.ndarray
    y_test: np.ndarray
    grid: np.ndarray
    truth: np.ndarray
    fitted: np.ndarray            # curve for the selected degree
    degrees: np.ndarray
    train_rmse: np.ndarray
    test_rmse: np.ndarray
    degree: int

    @property
    def best_degree(self) -> int:
        return int(self.degrees[np.argmin(self.test_rmse)])


def _true_function(x: np.ndarray) -> np.ndarray:
    return np.sin(2 * np.pi * x)


def _poly(degree: int):
    return make_pipeline(PolynomialFeatures(degree, include_bias=False), StandardScaler(), LinearRegression())


def overfitting_demo(degree: int, noise: float = 0.25, n_samples: int = 40, seed: int = 0) -> OverfittingDemo:
    """Fit polynomials of degree 1..MAX_DEGREE to noisy sine data; return errors and the chosen fit."""
    if not 1 <= degree <= MAX_DEGREE:
        raise ValueError(f"Degree must be between 1 and {MAX_DEGREE}.")
    rng = np.random.default_rng(seed)
    x = np.sort(rng.uniform(0, 1, n_samples))
    y = _true_function(x) + rng.normal(0, noise, n_samples)
    x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.5, random_state=seed)
    grid = np.linspace(0, 1, 300)

    degrees = np.arange(1, MAX_DEGREE + 1)
    train_rmse, test_rmse, fitted = [], [], None
    for d in degrees:
        model = _poly(int(d)).fit(x_train.reshape(-1, 1), y_train)
        train_rmse.append(np.sqrt(mean_squared_error(y_train, model.predict(x_train.reshape(-1, 1)))))
        test_rmse.append(np.sqrt(mean_squared_error(y_test, model.predict(x_test.reshape(-1, 1)))))
        if d == degree:
            fitted = model.predict(grid.reshape(-1, 1))
    return OverfittingDemo(x_train, y_train, x_test, y_test, grid, _true_function(grid), fitted, degrees,
                           np.array(train_rmse), np.array(test_rmse), degree)


# ---------------------------------------------------------------------------
# Gradient descent
# ---------------------------------------------------------------------------
@dataclass
class GradientDescentDemo:
    x: np.ndarray
    y: np.ndarray
    losses: np.ndarray
    weights: np.ndarray           # (steps + 1, 2): slope, intercept per step
    diverged: bool
    exact_slope: float
    exact_intercept: float
    learning_rate: float


def gradient_descent_demo(learning_rate: float, steps: int = 50, seed: int = 0) -> GradientDescentDemo:
    """Fit y = w·x + b by batch gradient descent on mean squared error, starting from w = b = 0."""
    if learning_rate <= 0:
        raise ValueError("The learning rate must be positive.")
    rng = np.random.default_rng(seed)
    x = rng.uniform(-2, 2, 60)
    y = 3 * x + 2 + rng.normal(0, 1, 60)
    w = b = 0.0
    losses = [float(np.mean((y - (w * x + b)) ** 2))]
    weights = [(w, b)]
    diverged = False
    for _ in range(steps):
        error = (w * x + b) - y
        w -= learning_rate * 2 * np.mean(error * x)
        b -= learning_rate * 2 * np.mean(error)
        loss = float(np.mean((y - (w * x + b)) ** 2))
        if not np.isfinite(loss) or loss > 1e8:
            diverged = True
            break
        losses.append(loss)
        weights.append((w, b))
    exact = LinearRegression().fit(x.reshape(-1, 1), y)
    return GradientDescentDemo(x, y, np.array(losses), np.array(weights), diverged,
                               float(exact.coef_[0]), float(exact.intercept_), learning_rate)


# ---------------------------------------------------------------------------
# Feature scaling
# ---------------------------------------------------------------------------
@dataclass
class ScalingDemo:
    stretch: float
    accuracy_raw: float
    accuracy_scaled: float
    data: pd.DataFrame


def scaling_demo(stretch: float = 1000.0, seed: int = 0) -> ScalingDemo:
    """KNN on Moons with one feature multiplied by ``stretch``, with and without standardisation."""
    data = generate_dataset("moons", n_samples=400, noise=0.2, random_state=seed).data
    data["feature_2"] = data["feature_2"] * stretch
    X, y = data[["feature_1", "feature_2"]], data["target"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=seed, stratify=y)
    raw = KNeighborsClassifier(5).fit(X_train, y_train)
    scaled = make_pipeline(StandardScaler(), KNeighborsClassifier(5)).fit(X_train, y_train)
    return ScalingDemo(stretch, float(raw.score(X_test, y_test)), float(scaled.score(X_test, y_test)), data)


# ---------------------------------------------------------------------------
# Cross-validation
# ---------------------------------------------------------------------------
@dataclass
class CrossValidationDemo:
    fold_scores: np.ndarray
    single_split_scores: np.ndarray   # accuracy from single splits with different seeds
    folds: int


def cross_validation_demo(folds: int = 5, algorithm_key: str = "decision_tree_classifier",
                          seed: int = 0) -> CrossValidationDemo:
    """Fold-by-fold accuracy, next to the spread of scores from ten single random splits."""
    if not 2 <= folds <= 10:
        raise ValueError("Use between 2 and 10 folds.")
    data = generate_dataset("moons", n_samples=200, noise=0.35, random_state=seed).data
    X, y = data[["feature_1", "feature_2"]], data["target"]
    features = ["feature_1", "feature_2"]
    scores = []
    for train_idx, val_idx in StratifiedKFold(folds, shuffle=True, random_state=seed).split(X, y):
        model = build_pipeline(algorithm_key, features, [], {}, seed).fit(X.iloc[train_idx], y.iloc[train_idx])
        scores.append(model.score(X.iloc[val_idx], y.iloc[val_idx]))
    single = []
    for split_seed in range(10):
        X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, random_state=split_seed, stratify=y)
        single.append(build_pipeline(algorithm_key, features, [], {}, seed).fit(X_tr, y_tr).score(X_te, y_te))
    return CrossValidationDemo(np.array(scores), np.array(single), folds)


# ---------------------------------------------------------------------------
# Regularisation
# ---------------------------------------------------------------------------
@dataclass
class RegularizationDemo:
    alphas: np.ndarray
    coefficients: np.ndarray       # (len(alphas), n_features)
    test_rmse: np.ndarray
    feature_names: list[str]
    true_coefficients: np.ndarray


def regularization_demo(seed: int = 0) -> RegularizationDemo:
    """Ridge coefficient paths on data where only 3 of 8 features matter and two are near-duplicates."""
    rng = np.random.default_rng(seed)
    n, p = 60, 8
    X = rng.normal(size=(n, p))
    X[:, 1] = X[:, 0] + rng.normal(0, 0.05, n)   # feature 2 almost copies feature 1
    true = np.array([2.0, 0.0, -3.0, 1.5, 0, 0, 0, 0])
    y = X @ true + rng.normal(0, 1.5, n)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.4, random_state=seed)
    scaler = StandardScaler().fit(X_train)
    alphas = np.logspace(-3, 3, 40)
    coefs, rmse = [], []
    for alpha in alphas:
        model = Ridge(alpha=alpha).fit(scaler.transform(X_train), y_train)
        coefs.append(model.coef_)
        rmse.append(np.sqrt(mean_squared_error(y_test, model.predict(scaler.transform(X_test)))))
    names = [f"feature_{i + 1}" for i in range(p)]
    return RegularizationDemo(alphas, np.array(coefs), np.array(rmse), names, true)
