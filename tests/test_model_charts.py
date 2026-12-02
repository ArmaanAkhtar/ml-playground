import numpy as np

from core.data_generator import generate_dataset
from core.model_trainer import train_model
from visualizations import classification as clf
from visualizations import regression as reg

FEATURES = ["feature_1", "feature_2"]


def test_classification_charts_binary_and_multiclass():
    for key, n_classes in (("moons", 2), ("blobs", 4)):
        data = generate_dataset(key, n_samples=200, n_classes=n_classes).data
        r = train_model(data, "target", FEATURES, [], "classification", "logistic_regression")
        cm_fig = clf.confusion_matrix_chart(r.test_evaluation.confusion, r.classes)
        assert len(cm_fig.layout.annotations) == n_classes ** 2
        roc = clf.roc_chart(r.y_test, r.scores, r.classes)
        assert len(roc.data) == 1 + (1 if n_classes == 2 else n_classes)  # reference line + curves
        assert clf.precision_recall_chart(r.y_test, r.scores, r.classes).data
        counts = clf.actual_vs_predicted_counts(r.y_test, r.y_pred, r.classes)
        assert sum(counts.data[0].y) == len(r.y_test) == sum(counts.data[1].y)


def test_svm_decision_scores_work_for_curves():
    data = generate_dataset("blobs", n_samples=200, n_classes=3).data
    r = train_model(data, "target", FEATURES, [], "classification", "svm_classifier")
    assert r.scores.shape == (len(r.y_test), 3)
    assert clf.roc_chart(r.y_test, r.scores, r.classes).data


def test_regression_charts():
    data = generate_dataset("linear_regression", n_samples=150, n_features=2).data
    r = train_model(data, "target", FEATURES, [], "regression", "linear_regression")
    assert len(reg.actual_vs_predicted(r.y_test, r.y_pred).data) == 2
    residual_fig = reg.residual_plot(r.y_test, r.y_pred)
    assert np.allclose(residual_fig.data[1].y, np.asarray(r.y_test) - r.y_pred)
    assert reg.residual_distribution(r.y_test, r.y_pred).data
