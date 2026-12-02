import numpy as np
import pytest

from core.evaluator import METRIC_INFO, evaluate_classification, evaluate_regression, overfitting_note


def test_binary_metrics_match_hand_calculation():
    y_true = ["no", "no", "no", "yes", "yes", "yes"]
    y_pred = ["no", "no", "yes", "yes", "yes", "no"]
    ev = evaluate_classification(y_true, y_pred, ["no", "yes"])
    # positive = "yes": TP=2, FP=1, FN=1
    assert ev.metrics["accuracy"] == pytest.approx(4 / 6)
    assert ev.metrics["precision"] == pytest.approx(2 / 3)
    assert ev.metrics["recall"] == pytest.approx(2 / 3)
    assert ev.positive_label == "yes"
    assert ev.confusion.tolist() == [[2, 1], [1, 2]]
    assert ev.metrics["roc_auc"] is None and any("no scores" in n for n in ev.notes)


def test_single_class_prediction_is_flagged_not_hidden():
    y_true = [0] * 8 + [1] * 2
    ev = evaluate_classification(y_true, [0] * 10, [0, 1])
    assert ev.metrics["accuracy"] == pytest.approx(0.8)
    assert ev.metrics["recall"] == 0 and ev.metrics["f1"] == 0
    assert any("only one class" in n for n in ev.notes)


def test_multiclass_uses_macro_average_and_ovr_auc():
    y_true = np.array([0, 0, 1, 1, 2, 2])
    scores = np.eye(3)[y_true] * 0.8 + 0.1
    ev = evaluate_classification(y_true, y_true, [0, 1, 2], scores)
    assert ev.averaging == "macro"
    assert ev.metrics["f1"] == 1.0
    assert ev.metrics["roc_auc"] == pytest.approx(1.0)


def test_auc_undefined_when_test_set_has_one_class():
    ev = evaluate_classification([1, 1, 1], [1, 0, 1], [0, 1], np.array([0.9, 0.2, 0.8]))
    assert ev.metrics["roc_auc"] is None
    assert any("only one class" in n for n in ev.notes)
    assert "roc_auc" not in ev.finite_metrics()


def test_confusion_matrix_keeps_classes_missing_from_test_set():
    ev = evaluate_classification(["a", "a", "b"], ["a", "b", "b"], ["a", "b", "c"])
    assert ev.confusion.shape == (3, 3)


def test_regression_metrics():
    ev = evaluate_regression([1.0, 2.0, 3.0, 4.0], [1.5, 2.0, 2.5, 5.0])
    assert ev.metrics["mae"] == pytest.approx(0.5)
    assert ev.metrics["mse"] == pytest.approx((0.25 + 0 + 0.25 + 1) / 4)
    assert ev.metrics["rmse"] == pytest.approx(np.sqrt(0.375))
    assert ev.metrics["r2"] == pytest.approx(1 - 1.5 / 5.0)


def test_r2_undefined_for_constant_target_and_negative_r2_explained():
    ev = evaluate_regression([2.0, 2.0, 2.0], [1.0, 2.0, 3.0])
    assert ev.metrics["r2"] is None and ev.notes
    bad = evaluate_regression([1.0, 2.0, 3.0], [3.0, 2.0, 1.0])
    assert bad.metrics["r2"] < 0 and any("negative" in n for n in bad.notes)


def test_metric_directions():
    assert METRIC_INFO["f1"].higher_is_better and METRIC_INFO["r2"].higher_is_better
    assert not METRIC_INFO["rmse"].higher_is_better and not METRIC_INFO["mae"].higher_is_better


def test_overfitting_note():
    assert "overfitting" in overfitting_note(1.0, 0.7, "f1")
    assert "underfitting" in overfitting_note(0.5, 0.48, "f1")
    assert "close" in overfitting_note(0.92, 0.9, "f1")
    assert overfitting_note(None, 0.9, "f1") is None
