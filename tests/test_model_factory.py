import numpy as np
import pytest
from sklearn.base import BaseEstimator

from core.model_factory import (
    ALGORITHMS,
    CLASSIFICATION,
    CLUSTERING,
    REGRESSION,
    count_by_problem_type,
    create_estimator,
    list_algorithms,
)


def test_registry_has_all_required_algorithms():
    assert count_by_problem_type() == {CLASSIFICATION: 6, REGRESSION: 5, CLUSTERING: 3}


@pytest.mark.parametrize("key", list(ALGORITHMS))
def test_every_algorithm_builds_and_fits(key):
    rng = np.random.default_rng(0)
    X = rng.normal(size=(60, 2))
    estimator = create_estimator(key)
    assert isinstance(estimator, BaseEstimator)

    problem_type = ALGORITHMS[key].problem_type
    if problem_type == CLASSIFICATION:
        y = (X[:, 0] > 0).astype(int)
        assert estimator.fit(X, y).predict(X).shape == (60,)
    elif problem_type == REGRESSION:
        y = 3 * X[:, 0] + rng.normal(scale=0.1, size=60)
        assert estimator.fit(X, y).predict(X).shape == (60,)
    else:
        assert estimator.fit_predict(X).shape == (60,)


def test_params_override_defaults_and_seed_is_applied():
    model = create_estimator("random_forest_classifier", {"n_estimators": 7}, random_state=123)
    assert model.n_estimators == 7
    assert model.random_state == 123


def test_polynomial_degree_param():
    model = create_estimator("polynomial_regression", {"degree": 3})
    assert model.named_steps["poly"].degree == 3


def test_unknown_algorithm_and_bad_params_raise():
    with pytest.raises(ValueError):
        create_estimator("not_a_model")
    with pytest.raises(ValueError):
        create_estimator("knn_classifier", {"not_a_param": 1})
    with pytest.raises(ValueError):
        list_algorithms("forecasting")
