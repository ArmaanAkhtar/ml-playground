import numpy as np
import pytest

from core.learning_content import ALGORITHM_GUIDES, TOPICS
from core.learning_demos import (
    MAX_DEGREE, cross_validation_demo, gradient_descent_demo, overfitting_demo, regularization_demo, scaling_demo,
)
from core.model_factory import ALGORITHMS
from visualizations import learning as charts

REQUIRED_TOPICS = {"supervised", "unsupervised", "regression", "classification", "clustering", "train_test",
                   "overfitting", "bias_variance", "gradient_descent", "scaling", "cross_validation",
                   "regularization", "evaluation"}


def test_every_algorithm_has_a_complete_ten_part_guide():
    assert set(ALGORITHM_GUIDES) == set(ALGORITHMS)
    for key, guide in ALGORITHM_GUIDES.items():
        spec = ALGORITHMS[key]
        assert spec.intuition and spec.equation, key
        for part in ("what", "problem", "how", "equations", "advantages", "disadvantages", "use_cases",
                     "example", "mistakes"):
            assert getattr(guide, part), f"{key} is missing '{part}'"


def test_all_required_topics_exist():
    assert REQUIRED_TOPICS <= set(TOPICS)
    for topic in TOPICS.values():
        assert topic.title and topic.summary and len(topic.body) > 200


def test_overfitting_demo_shows_the_u_shape():
    demo = overfitting_demo(3)
    assert demo.train_rmse[-1] < demo.train_rmse[0]           # more complex fits training data better
    assert demo.test_rmse[-1] > demo.test_rmse.min()           # but the most complex is not best on test
    assert 1 < demo.best_degree < MAX_DEGREE
    with pytest.raises(ValueError):
        overfitting_demo(0)


def test_gradient_descent_converges_or_diverges_by_learning_rate():
    good = gradient_descent_demo(0.1, steps=100)
    assert not good.diverged
    assert good.weights[-1][0] == pytest.approx(good.exact_slope, abs=0.01)
    assert good.losses[-1] < good.losses[0]
    assert gradient_descent_demo(1.0, steps=100).diverged
    slow = gradient_descent_demo(0.001, steps=20)
    assert abs(slow.weights[-1][0] - slow.exact_slope) > 1


def test_scaling_helps_knn_when_one_feature_is_stretched():
    demo = scaling_demo(1000)
    assert demo.accuracy_scaled > demo.accuracy_raw + 0.05


def test_cross_validation_demo():
    demo = cross_validation_demo(4)
    assert len(demo.fold_scores) == 4 and len(demo.single_split_scores) == 10
    assert demo.single_split_scores.max() > demo.single_split_scores.min()


def test_regularization_shrinks_weights():
    demo = regularization_demo()
    sizes = np.abs(demo.coefficients).sum(axis=1)
    assert sizes[-1] < sizes[0] * 0.2


def test_demo_charts_build():
    assert charts.overfitting_fit_chart(overfitting_demo(5)).data
    assert charts.overfitting_error_chart(overfitting_demo(5)).data
    gd = gradient_descent_demo(0.1)
    assert charts.gradient_descent_chart(gd).data and charts.gradient_descent_fit_chart(gd).data
    sd = scaling_demo(100)
    assert charts.scaling_chart(sd).data and charts.scaling_data_chart(sd).data
    assert charts.cross_validation_chart(cross_validation_demo(5)).data
    rd = regularization_demo()
    assert len(charts.regularization_chart(rd, 1.0).data) == 8
