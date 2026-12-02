import io

import joblib
import numpy as np
import pandas as pd
import pytest

from core.data_generator import generate_dataset
from core.experiment_manager import ExperimentManager
from core.model_exporter import (
    experiment_report, experiments_table, export_model, model_bundle, record_from_result,
)
from core.model_trainer import train_clustering, train_model


@pytest.fixture
def mixed():
    rng = np.random.default_rng(0)
    n = 200
    df = pd.DataFrame({"age": rng.integers(18, 70, n).astype(float), "spend": rng.normal(100, 30, n),
                       "plan": rng.choice(["basic", "plus", "pro"], n)})
    df["label"] = np.where(df["spend"] > 100, "high", "low")
    df.loc[:9, "age"] = np.nan
    return df


META = {"name": "test data", "source": "unit test", "target": "label", "features": ["age", "spend", "plan"]}


def load(data: bytes) -> dict:
    return joblib.load(io.BytesIO(data))


def test_exported_model_predicts_raw_new_data_including_gaps_and_categories(mixed):
    result = train_model(mixed, "label", ["age", "spend"], ["plan"], "classification", "random_forest_classifier")
    bundle = load(export_model(result, META))
    assert bundle["features"] == ["age", "spend", "plan"]
    assert bundle["classes"] == ["high", "low"]
    assert bundle["metrics_measured_on"] == "held-out test set"
    new = pd.DataFrame({"age": [30.0, np.nan], "spend": [150.0, 40.0], "plan": ["pro", "unseen-plan"]})
    predictions = bundle["pipeline"].predict(new[bundle["features"]])
    assert list(predictions) == ["high", "low"]


def test_exported_model_matches_in_app_predictions(mixed):
    result = train_model(mixed, "label", ["age", "spend"], ["plan"], "classification", "logistic_regression")
    bundle = load(export_model(result, META))
    assert np.array_equal(bundle["pipeline"].predict(result.X_test), result.y_pred)


def test_regression_and_clustering_bundles():
    reg = generate_dataset("linear_regression", n_samples=120, n_features=2).data
    r = train_model(reg, "target", ["feature_1", "feature_2"], [], "regression", "svr")
    assert load(export_model(r, {**META, "target": "target"}))["target"] == "target"

    blobs = generate_dataset("blobs", n_samples=150).data
    km = train_clustering(blobs, ["feature_1", "feature_2"], [], "kmeans", {"n_clusters": 3})
    bundle = load(export_model(km, META))
    assert bundle["target"] is None and bundle["metrics_measured_on"] == "all rows"
    assert len(bundle["pipeline"].predict(blobs[["feature_1", "feature_2"]].head(5))) == 5

    db = train_clustering(blobs, ["feature_1", "feature_2"], [], "dbscan", {"eps": 0.5, "min_samples": 5})
    assert "cannot assign new points" in model_bundle(db, META)["usage"]


def test_report_and_table_from_saved_experiment(tmp_path, mixed):
    result = train_model(mixed, "label", ["age", "spend"], ["plan"], "classification", "logistic_regression")
    record = record_from_result(result, META, "My run")
    manager = ExperimentManager(tmp_path / "x.db")
    saved = manager.get(manager.save(record))
    report = experiment_report(saved)
    assert report.startswith("# Experiment report: My run")
    assert "| F1-score |" in report and "Logistic Regression" in report and "test_size" in report
    table = experiments_table([saved])
    assert table.loc[0, "Algorithm"] == "Logistic Regression"
    assert table.loc[0, "F1-score"] == pytest.approx(result.test_evaluation.metrics["f1"])


def test_manager_get_and_list_all(tmp_path, mixed):
    result = train_model(mixed, "label", ["age"], [], "classification", "gaussian_nb")
    manager = ExperimentManager(tmp_path / "y.db")
    ids = [manager.save(record_from_result(result, META, f"run {i}")) for i in range(12)]
    assert len(manager.list_all()) == 12 and manager.list_all()[0].id == ids[-1]
    assert manager.get(ids[3]).name == "run 3"
    assert manager.get(9999) is None


def test_report_for_unsaved_run_does_not_pretend_it_was_saved(mixed):
    result = train_model(mixed, "label", ["age", "spend"], ["plan"], "classification", "gaussian_nb")
    report = experiment_report(record_from_result(result, META, "draft"))
    assert "not saved yet" in report and "**Saved:**" not in report
    assert "**Features:** age, spend, plan" in report
