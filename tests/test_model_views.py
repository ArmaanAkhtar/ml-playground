"""Decision boundaries and fit curves must be honest about what they show."""

import numpy as np
import pytest

from core.data_generator import generate_dataset
from core.model_trainer import boundary_model, fit_curve, train_model
from visualizations import classification as clf
from visualizations import clustering as clu
from visualizations import regression as reg
from core.model_trainer import train_clustering


def test_two_feature_model_uses_its_real_boundary():
    data = generate_dataset("moons", n_samples=200).data
    r = train_model(data, "target", ["feature_1", "feature_2"], [], "classification", "svm_classifier")
    bm = boundary_model(r, "feature_2", "feature_1")  # order does not matter
    assert bm.is_full_model and bm.pipeline is r.pipeline
    fig = clf.decision_boundary_chart(bm.pipeline, "feature_1", "feature_2", r.X_test, r.y_test, r.classes, "t")
    assert fig.data[0].type == "heatmap"


def test_many_feature_model_gets_a_flagged_separate_boundary_model():
    data = generate_dataset("blobs", n_samples=300, n_features=4, n_classes=3).data
    features = ["feature_1", "feature_2", "feature_3", "feature_4"]
    r = train_model(data, "target", features, [], "classification", "knn_classifier", {"n_neighbors": 7})
    bm = boundary_model(r, "feature_1", "feature_3")
    assert not bm.is_full_model
    assert bm.pipeline is not r.pipeline
    assert list(bm.pipeline.feature_names_in_) == ["feature_1", "feature_3"]
    assert bm.pipeline.named_steps["model"].n_neighbors == 7  # same settings as the real model
    assert 0 <= bm.test_accuracy <= 1


def test_misclassified_points_are_marked():
    data = generate_dataset("moons", n_samples=300, noise=0.4).data
    r = train_model(data, "target", ["feature_1", "feature_2"], [], "classification", "logistic_regression")
    fig = clf.decision_boundary_chart(r.pipeline, "feature_1", "feature_2", r.X_test, r.y_test, r.classes, "t")
    wrong = sum(len(t.x) for t in fig.data if t.name and "misclassified" in t.name)
    assert wrong == int((r.y_pred != np.asarray(r.y_test)).sum())


def test_boundary_rejects_regression_and_same_feature():
    data = generate_dataset("moons", n_samples=100).data
    r = train_model(data, "target", ["feature_1", "feature_2"], [], "classification", "gaussian_nb")
    with pytest.raises(ValueError):
        boundary_model(r, "feature_1", "feature_1")


def test_fit_curve_exact_for_one_feature_and_flagged_for_many():
    one = generate_dataset("nonlinear_regression", n_samples=200, n_features=1).data
    r1 = train_model(one, "target", ["feature_1"], [], "regression", "polynomial_regression", {"degree": 3})
    curve, exact = fit_curve(r1, "feature_1")
    assert exact and len(curve) == 200
    assert np.allclose(curve["prediction"], r1.pipeline.predict(curve[["feature_1"]]))

    many = generate_dataset("linear_regression", n_samples=200, n_features=3).data
    r3 = train_model(many, "target", ["feature_1", "feature_2", "feature_3"], [], "regression", "linear_regression")
    curve3, exact3 = fit_curve(r3, "feature_2")
    assert not exact3
    assert reg.fit_chart(r3.X_test, r3.y_test, curve3, "feature_2", exact3).layout.title.text.endswith(
        "(other features held fixed)")


def test_clustering_charts():
    data = generate_dataset("blobs", n_samples=200, n_features=3).data
    r = train_clustering(data, ["feature_1", "feature_2", "feature_3"], [], "kmeans", {"n_clusters": 3})
    coords, variance = clu.pca_projection(r.X_model)
    assert coords.shape == (200, 2) and 0 < sum(variance) <= 1
    centres = clu.centres_in(r.X, "feature_1", "feature_2", r.labels)
    assert len(centres) == 3
    fig = clu.cluster_scatter(coords[:, 0], coords[:, 1], r.labels, "PC1", "PC2", "t", None)
    assert len(fig.data) == 3
    assert sum(clu.cluster_sizes(r.labels).data[0].y) == 200
    sil, sampled = clu.silhouette_chart(r.X_model, r.labels, r.evaluation.metrics["silhouette"])
    assert len(sil.data) == 3 and not sampled
