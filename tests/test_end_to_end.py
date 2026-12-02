"""A messy real-world CSV through every stage of the app's core: upload -> prepare -> train -> compare -> export."""

import io

import joblib
import numpy as np
import pandas as pd
import pytest

from core.comparison import compare_clustering, compare_supervised
from core.data_processor import default_features, infer_problem_type, load_csv, prepare_dataset
from core.model_exporter import export_model
from core.model_factory import CLASSIFICATION, CLUSTERING, REGRESSION, default_ui_values, list_algorithms, ui_to_params
from core.model_trainer import train_clustering, train_model


@pytest.fixture(scope="module")
def messy_csv() -> bytes:
    rng = np.random.default_rng(42)
    n = 400
    spend = rng.gamma(2, 40, n).round(2)
    tenure = rng.integers(1, 72, n)
    plan = rng.choice(["basic", "plus", "pro"], n, p=[0.5, 0.3, 0.2])
    risk = 0.02 * spend - 0.05 * tenure + (plan == "basic") * 1.0 + rng.normal(0, 1, n)
    df = pd.DataFrame({
        "customer_id": np.arange(1001, 1001 + n),
        "age": rng.integers(18, 75, n).astype(float),
        "monthly_spend": spend,
        "tenure_months": tenure,
        "plan": plan,
        "signup_date": pd.date_range("2022-01-01", periods=n, freq="D").strftime("%Y-%m-%d"),
        "churned": np.where(risk > np.quantile(risk, 0.85), "yes", "no"),  # 15% positive: imbalanced
        "lifetime_value": (spend * tenure * 0.9 + rng.normal(0, 50, n)).round(2),
    })
    df.loc[rng.choice(n, 25, replace=False), "age"] = np.nan
    df.loc[rng.choice(n, 10, replace=False), "plan"] = np.nan
    df = pd.concat([df, df.head(5)], ignore_index=True)  # duplicate rows
    return df.to_csv(index=False, sep=";").encode("cp1252")


@pytest.fixture(scope="module")
def raw(messy_csv):
    return load_csv(messy_csv, "customers.csv").data


def test_upload_and_feature_selection(raw):
    assert raw.shape == (405, 8)
    features, excluded = default_features(raw, "churned")
    assert set(excluded) >= {"customer_id", "signup_date"}
    assert infer_problem_type(raw["churned"]) == CLASSIFICATION
    assert infer_problem_type(raw["lifetime_value"]) == REGRESSION


@pytest.fixture(scope="module")
def churn(raw):
    features, _ = default_features(raw, "churned")
    features = [f for f in features if f != "lifetime_value"]
    prepared = prepare_dataset(raw, "churned", features, CLASSIFICATION)
    assert prepared.is_valid and len(prepared.data) == 405   # nothing silently dropped
    return prepared


@pytest.mark.parametrize("key", [a.key for a in list_algorithms(CLASSIFICATION)])
def test_every_classifier_on_messy_data(churn, key):
    r = train_model(churn.data, "churned", churn.numeric_features, churn.categorical_features, CLASSIFICATION, key,
                    ui_to_params(key, default_ui_values(key)))
    assert r.stratified
    assert r.y_test.value_counts(normalize=True)["yes"] == pytest.approx(0.15, abs=0.03)
    assert r.test_evaluation.metrics["accuracy"] > 0.5
    bundle = joblib.load(io.BytesIO(export_model(r, {"name": "customers.csv", "source": "csv", "target": "churned",
                                                     "features": churn.features})))
    new = pd.DataFrame({"age": [np.nan], "monthly_spend": [80.0], "tenure_months": [3], "plan": ["enterprise"]})
    assert bundle["pipeline"].predict(new[bundle["features"]])[0] in {"yes", "no"}


@pytest.mark.parametrize("key", [a.key for a in list_algorithms(REGRESSION)])
def test_every_regressor_on_messy_data(raw, key):
    prepared = prepare_dataset(raw, "lifetime_value", ["age", "monthly_spend", "tenure_months", "plan"], REGRESSION)
    r = train_model(prepared.data, "lifetime_value", prepared.numeric_features, prepared.categorical_features,
                    REGRESSION, key, ui_to_params(key, default_ui_values(key)))
    assert r.test_evaluation.metrics["rmse"] > 0


def test_comparison_and_clustering_on_messy_data(churn):
    keys = [a.key for a in list_algorithms(CLASSIFICATION)]
    result = compare_supervised(churn.data, "churned", churn.numeric_features, churn.categorical_features,
                                CLASSIFICATION, keys, cv_folds=5)
    assert len(result.successful) == 6
    assert result.best("f1") is not None
    clusters = compare_clustering(churn.data, churn.numeric_features, churn.categorical_features,
                                  [a.key for a in list_algorithms(CLUSTERING)], true_labels=churn.data["churned"])
    assert all(s.error is None for s in clusters.scores)
    km = train_clustering(churn.data, churn.numeric_features, churn.categorical_features, "kmeans", {"n_clusters": 4})
    assert km.evaluation.n_clusters == 4
