import numpy as np
import pandas as pd
import pytest

from core.comparison import compare_clustering, compare_supervised
from core.data_generator import generate_dataset
from core.model_factory import list_algorithms
from visualizations import comparison as charts

FEATURES = ["feature_1", "feature_2"]


@pytest.fixture(scope="module")
def moons():
    return generate_dataset("moons", n_samples=300, noise=0.3, random_state=0).data


@pytest.fixture(scope="module")
def classification_result(moons):
    keys = [a.key for a in list_algorithms("classification")]
    return compare_supervised(moons, "target", FEATURES, [], "classification", keys, cv_folds=5)


def test_all_models_scored_with_validation_and_test(classification_result):
    r = classification_result
    assert r.cv_folds == 5 and r.train_rows + r.test_rows == 300
    assert len(r.successful) == 6
    for s in r.successful:
        assert s.validation_mean["f1"] is not None and s.validation_std["f1"] is not None
        assert s.test["f1"] is not None and s.training_seconds >= 0


def test_ranking_uses_validation_not_test(classification_result):
    r = classification_result
    ranked = r.ranked("f1")
    values = [s.validation_mean["f1"] for s in ranked]
    assert values == sorted(values, reverse=True)
    assert r.best("f1") is ranked[0]


def test_lower_is_better_metrics_rank_ascending():
    data = generate_dataset("nonlinear_regression", n_samples=200).data
    r = compare_supervised(data, "target", FEATURES, [], "regression",
                           ["linear_regression", "random_forest_regressor"], cv_folds=3)
    assert r.best("rmse").algorithm_key == "random_forest_regressor"
    assert r.best("r2").algorithm_key == "random_forest_regressor"


def test_same_split_gives_same_test_score_as_individual_training(moons):
    from core.model_trainer import train_model
    r = compare_supervised(moons, "target", FEATURES, [], "classification", ["logistic_regression"],
                           test_size=0.25, random_state=7, cv_folds=0)
    single = train_model(moons, "target", FEATURES, [], "classification", "logistic_regression",
                         test_size=0.25, random_state=7)
    assert r.scores[0].test["f1"] == pytest.approx(single.test_evaluation.metrics["f1"])
    assert r.ranking_source() == "test"


def test_cv_folds_reduced_when_smallest_class_is_small():
    df = pd.DataFrame({"x": np.arange(60.0), "y": np.r_[np.zeros(56), np.ones(4)]})
    r = compare_supervised(df, "y", ["x"], [], "classification", ["gaussian_nb"], cv_folds=5)
    assert r.cv_folds == 3
    assert any("folds instead of 5" in n for n in r.notes)


def test_failing_model_does_not_stop_the_others(moons, monkeypatch):
    import core.comparison as comparison
    real = comparison.build_pipeline

    def broken(key, *args, **kwargs):
        if key == "knn_classifier":
            raise ValueError("boom")
        return real(key, *args, **kwargs)

    monkeypatch.setattr(comparison, "build_pipeline", broken)
    r = compare_supervised(moons, "target", FEATURES, [], "classification",
                           ["knn_classifier", "gaussian_nb"], cv_folds=3)
    assert r.scores[0].error == "boom" and r.scores[1].error is None
    assert r.best("f1").algorithm_key == "gaussian_nb"
    assert "boom" in r.to_frame()["Error"].tolist()


def test_invalid_requests():
    data = generate_dataset("moons", n_samples=100).data
    with pytest.raises(ValueError):
        compare_supervised(data, "target", FEATURES, [], "classification", [])
    with pytest.raises(ValueError):
        compare_supervised(data, "target", FEATURES, [], "classification", ["linear_regression"])
    with pytest.raises(ValueError):
        compare_supervised(data, "target", FEATURES, [], "classification", ["gaussian_nb"], cv_folds=7)


def test_clustering_comparison(moons):
    r = compare_clustering(moons, FEATURES, [], ["kmeans", "dbscan", "agglomerative"], true_labels=moons["target"])
    assert r.ranking_source() == "all rows"
    frame = r.to_frame()
    assert {"Silhouette score", "Clusters found", "Adjusted Rand index"} <= set(frame.columns)
    assert r.best("silhouette") is not None


def test_comparison_charts(classification_result):
    fig = charts.metric_comparison_chart(classification_result, "f1")
    assert [t.name for t in fig.data] == ["Test set", "Validation (5-fold mean)"]
    assert fig.data[0].y[-1] == classification_result.best("f1").name  # best drawn on top
    assert charts.training_time_chart(classification_result).data


def test_ties_are_detected_instead_of_hiding_them():
    easy = generate_dataset("blobs", n_samples=200, n_classes=2, noise=0.3, random_state=1).data
    r = compare_supervised(easy, "target", FEATURES, [], "classification",
                           ["logistic_regression", "gaussian_nb", "svm_classifier"], cv_folds=3)
    assert len(r.tied_best("f1")) == 3
