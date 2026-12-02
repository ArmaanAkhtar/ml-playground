import numpy as np
import pandas as pd
import pytest

from core.data_generator import generate_dataset
from core.model_factory import (
    ALGORITHMS, CLASSIFICATION, REGRESSION, default_ui_values, list_algorithms, ui_to_params,
)
from core.model_trainer import build_pipeline, split_data, train_model

FEATURES = ["feature_1", "feature_2"]


@pytest.fixture(scope="module")
def moons():
    return generate_dataset("moons", n_samples=300, noise=0.2, random_state=0).data


@pytest.fixture(scope="module")
def curve():
    return generate_dataset("nonlinear_regression", n_samples=300, n_features=2, random_state=0).data


@pytest.fixture
def mixed():
    """Numeric + categorical features with missing values and string labels."""
    rng = np.random.default_rng(0)
    n = 200
    df = pd.DataFrame({
        "age": rng.integers(18, 70, n).astype(float),
        "spend": rng.normal(100, 30, n),
        "plan": rng.choice(["basic", "plus", "pro"], n),
    })
    df["label"] = np.where(df["spend"] + rng.normal(0, 10, n) > 100, "high", "low")
    df.loc[:9, "age"] = np.nan
    df.loc[10:14, "plan"] = np.nan
    return df


@pytest.mark.parametrize("key", [a.key for a in list_algorithms(CLASSIFICATION)])
def test_every_classifier_trains_with_default_controls(moons, key):
    params = ui_to_params(key, default_ui_values(key))
    result = train_model(moons, "target", FEATURES, [], CLASSIFICATION, key, params)
    metrics = result.test_evaluation.metrics
    assert 0.6 < metrics["accuracy"] <= 1.0
    assert metrics["roc_auc"] is not None
    assert result.test_evaluation.confusion.sum() == len(result.y_test)
    assert result.training_seconds >= 0


@pytest.mark.parametrize("key", [a.key for a in list_algorithms(REGRESSION)])
def test_every_regressor_trains_with_default_controls(curve, key):
    params = ui_to_params(key, default_ui_values(key))
    result = train_model(curve, "target", FEATURES, [], REGRESSION, key, params)
    metrics = result.test_evaluation.metrics
    assert metrics["rmse"] == pytest.approx(np.sqrt(metrics["mse"]))
    assert metrics["r2"] is not None


def test_mixed_types_and_missing_values_are_handled_in_pipeline(mixed):
    result = train_model(mixed, "label", ["age", "spend"], ["plan"], CLASSIFICATION, "logistic_regression")
    assert result.test_evaluation.metrics["accuracy"] > 0.7
    assert any("one-hot" in n for n in result.notes)
    assert any("Missing feature values" in n for n in result.notes)
    assert result.classes == ["high", "low"]


def test_preprocessing_learns_from_training_rows_only(mixed):
    """The imputer's median must come from the training split, not the full dataset (no leakage)."""
    result = train_model(mixed, "label", ["age", "spend"], ["plan"], CLASSIFICATION, "logistic_regression",
                         test_size=0.3, random_state=3)
    numeric = result.pipeline.named_steps["preprocess"].named_transformers_["numeric"]
    learned_median = numeric.named_steps["impute"].statistics_[0]
    scaler_mean = numeric.named_steps["scale"].mean_[1]
    assert learned_median == pytest.approx(result.X_train["age"].median())
    assert scaler_mean == pytest.approx(result.X_train["spend"].mean())
    assert learned_median != pytest.approx(mixed["age"].median()) or scaler_mean != pytest.approx(mixed["spend"].mean())


def test_scaling_only_for_scale_sensitive_algorithms(mixed):
    tree = build_pipeline("decision_tree_classifier", ["age"], [], {})
    svm = build_pipeline("svm_classifier", ["age"], [], {})
    tree_steps = {name: t for name, t, _ in tree.named_steps["preprocess"].transformers}["numeric"].named_steps
    svm_steps = {name: t for name, t, _ in svm.named_steps["preprocess"].transformers}["numeric"].named_steps
    assert "scale" not in tree_steps and "scale" in svm_steps


def test_stratified_split_keeps_class_proportions():
    y = pd.Series([0] * 180 + [1] * 20)
    X = pd.DataFrame({"x": range(200)})
    _, _, y_train, y_test, stratified, note = split_data(X, y, CLASSIFICATION, 0.25, 0)
    assert stratified and note is None
    assert y_test.mean() == pytest.approx(0.1, abs=0.02)
    assert y_train.mean() == pytest.approx(0.1, abs=0.02)


def test_falls_back_to_random_split_when_a_class_has_one_row():
    y = pd.Series([0] * 30 + [1] * 29 + [2])
    X = pd.DataFrame({"x": range(60)})
    *_, stratified, note = split_data(X, y, CLASSIFICATION, 0.25, 0)
    assert not stratified and "one row" in note


def test_same_seed_same_result_different_seed_different_split(moons):
    a = train_model(moons, "target", FEATURES, [], CLASSIFICATION, "random_forest_classifier", random_state=5)
    b = train_model(moons, "target", FEATURES, [], CLASSIFICATION, "random_forest_classifier", random_state=5)
    c = train_model(moons, "target", FEATURES, [], CLASSIFICATION, "random_forest_classifier", random_state=6)
    assert np.array_equal(a.y_pred, b.y_pred)
    assert not a.X_test.index.equals(c.X_test.index)


def test_zero_max_depth_means_unlimited():
    assert ui_to_params("decision_tree_classifier", {"max_depth": 0})["max_depth"] is None
    assert ui_to_params("decision_tree_classifier", {"max_depth": 4})["max_depth"] == 4
    assert ui_to_params("logistic_regression", {"class_weight": "None"})["class_weight"] is None


def test_every_ui_default_builds_a_valid_estimator():
    from core.model_factory import create_estimator
    for key in ALGORITHMS:
        create_estimator(key, ui_to_params(key, default_ui_values(key)))


@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({"algorithm_key": "linear_regression"}, "regression algorithm"),
        ({"test_size": 0.9}, "Test size"),
        ({"numeric_features": [], "categorical_features": []}, "At least one feature"),
        ({"target": "missing"}, "does not contain"),
        ({"problem_type": "clustering", "algorithm_key": "kmeans"}, "classification and regression only"),
    ],
)
def test_invalid_training_requests_raise(moons, kwargs, message):
    args = dict(data=moons, target="target", numeric_features=FEATURES, categorical_features=[],
                problem_type=CLASSIFICATION, algorithm_key="logistic_regression")
    args.update(kwargs)
    with pytest.raises(ValueError, match=message):
        train_model(**args)


def test_knn_with_more_neighbours_than_rows_gives_a_clear_error():
    small = generate_dataset("moons", n_samples=24).data
    with pytest.raises(ValueError, match="more than the 18 training rows"):
        train_model(small, "target", FEATURES, [], CLASSIFICATION, "knn_classifier", {"n_neighbors": 30})


def test_polynomial_explosion_is_blocked_before_training():
    wide = generate_dataset("linear_regression", n_samples=100, n_features=20).data
    features = [f"feature_{i}" for i in range(1, 21)]
    with pytest.raises(ValueError, match="polynomial terms"):
        train_model(wide, "target", features, [], REGRESSION, "polynomial_regression", {"degree": 6})
    train_model(wide, "target", features, [], REGRESSION, "polynomial_regression", {"degree": 2})  # 230 terms: fine
