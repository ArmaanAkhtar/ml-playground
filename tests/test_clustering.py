import numpy as np
import pandas as pd
import pytest

from core.data_generator import generate_dataset
from core.evaluator import evaluate_clustering
from core.model_factory import ALGORITHMS, CLUSTERING, default_ui_values, ui_to_params
from core.model_trainer import MAX_ROWS_AGGLOMERATIVE, train_clustering

FEATURES = ["feature_1", "feature_2"]


@pytest.fixture(scope="module")
def blobs():
    return generate_dataset("blobs", n_samples=300, n_classes=3, noise=0.5, random_state=0).data


@pytest.mark.parametrize("key", [k for k, s in ALGORITHMS.items() if s.problem_type == CLUSTERING])
def test_each_algorithm_finds_well_separated_blobs(blobs, key):
    result = train_clustering(blobs, FEATURES, [], key, ui_to_params(key, default_ui_values(key)),
                              true_labels=blobs["target"])
    ev = result.evaluation
    assert ev.n_clusters == 3
    assert ev.metrics["silhouette"] > 0.6
    assert ev.metrics["adjusted_rand"] > 0.9
    assert len(result.labels) == len(blobs)
    assert result.X_model.shape == (len(blobs), 2)


def test_kmeans_is_reproducible_with_seed(blobs):
    a = train_clustering(blobs, FEATURES, [], "kmeans", {"n_clusters": 4}, random_state=1)
    b = train_clustering(blobs, FEATURES, [], "kmeans", {"n_clusters": 4}, random_state=1)
    assert np.array_equal(a.labels, b.labels)


def test_dbscan_noise_is_reported_and_excluded():
    rng = np.random.default_rng(0)
    X = np.vstack([rng.normal(0, 0.1, (50, 2)), rng.normal(5, 0.1, (50, 2)), rng.uniform(-10, 15, (5, 2))])
    labels = np.array([0] * 50 + [1] * 50 + [-1] * 5)
    ev = evaluate_clustering(X, labels)
    assert ev.n_clusters == 2 and ev.n_noise == 5
    assert ev.metrics["silhouette"] > 0.9  # computed without the noise points
    assert any("noise" in n for n in ev.notes)


def test_single_cluster_gives_no_scores_and_explains_why():
    ev = evaluate_clustering(np.random.default_rng(0).normal(size=(40, 2)), np.zeros(40, dtype=int))
    assert ev.metrics["silhouette"] is None and ev.metrics["davies_bouldin"] is None
    assert any("Only 1 cluster" in n for n in ev.notes)


def test_dbscan_with_huge_eps_merges_everything(blobs):
    result = train_clustering(blobs, FEATURES, [], "dbscan", {"eps": 3.0, "min_samples": 5})
    assert result.evaluation.n_clusters == 1
    assert result.evaluation.metrics["silhouette"] is None


def test_mixed_features_with_missing_values():
    rng = np.random.default_rng(1)
    df = pd.DataFrame({"a": rng.normal(size=120), "b": rng.normal(size=120), "kind": rng.choice(["x", "y"], 120)})
    df.loc[:5, "a"] = np.nan
    result = train_clustering(df, ["a", "b"], ["kind"], "kmeans", {"n_clusters": 2})
    assert result.X_model.shape == (120, 4)  # 2 numeric + 2 one-hot columns
    assert any("Missing feature values" in n for n in result.notes)


def test_agglomerative_row_limit():
    big = pd.DataFrame({"a": np.zeros(MAX_ROWS_AGGLOMERATIVE + 1), "b": np.zeros(MAX_ROWS_AGGLOMERATIVE + 1)})
    with pytest.raises(ValueError, match="limited"):
        train_clustering(big, ["a", "b"], [], "agglomerative", {"n_clusters": 2})


@pytest.mark.parametrize("kwargs, message", [
    ({"algorithm_key": "logistic_regression"}, "not a clustering"),
    ({"numeric_features": []}, "At least one feature"),
    ({"params": {"n_clusters": 1000}}, "smaller than the number of rows"),
])
def test_invalid_clustering_requests(blobs, kwargs, message):
    args = dict(data=blobs.head(50), numeric_features=FEATURES, categorical_features=[], algorithm_key="kmeans",
                params={"n_clusters": 3})
    args.update(kwargs)
    with pytest.raises(ValueError, match=message):
        train_clustering(**args)
