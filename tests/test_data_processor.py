import numpy as np
import pandas as pd
import pytest

from core.data_processor import (
    CATEGORICAL, DATETIME, MISSING_DROP_ROWS, NUMERIC, TEXT, column_kind, dataset_meta, dataset_quality_issues,
    default_features, find_identical_columns, infer_problem_type, load_csv, prepare_dataset, profile_columns,
)
from core.model_factory import CLASSIFICATION, CLUSTERING, REGRESSION
from utils.validation import ERROR, WARNING


def to_csv_bytes(df: pd.DataFrame, **kwargs) -> bytes:
    return df.to_csv(index=False, **kwargs).encode("utf-8")


@pytest.fixture
def customers():
    rng = np.random.default_rng(0)
    n = 120
    df = pd.DataFrame({
        "customer_id": np.arange(1, n + 1),
        "age": rng.integers(18, 70, n).astype(float),
        "income": rng.normal(50_000, 12_000, n).round(2),
        "plan": rng.choice(["basic", "plus", "pro"], n),
        "signup": pd.date_range("2024-01-01", periods=n, freq="D").strftime("%Y-%m-%d"),
        "churned": rng.choice(["yes", "no"], n, p=[0.3, 0.7]),
    })
    df.loc[[3, 10, 25], "age"] = np.nan
    return df


# ---------- loading ----------
def test_load_valid_csv(customers):
    loaded = load_csv(to_csv_bytes(customers), "customers.csv")
    assert loaded.data.shape == customers.shape
    assert loaded.delimiter == ","


def test_semicolon_and_cp1252_files():
    raw = "name;value;label\nCaf\xe9;1;a\nNa\xefve;2;b\n".encode("cp1252")
    loaded = load_csv(raw, "x.csv")
    assert list(loaded.data.columns) == ["name", "value", "label"]
    assert loaded.data.iloc[0, 0] == "Caf\xe9"
    assert loaded.encoding == "cp1252"


def test_duplicate_column_names_are_reported():
    loaded = load_csv(b"a,b,a\n1,2,3\n4,5,6\n", "dup.csv")
    assert list(loaded.data.columns) == ["a", "b", "a.1"]
    assert any("Duplicate column names" in i.message for i in loaded.issues)


@pytest.mark.parametrize(
    "raw, name",
    [
        (b"a,b\n1,2\n", "data.xlsx"),          # wrong extension
        (b"", "empty.csv"),                    # empty
        (b"PK\x03\x04\x00\x00binary", "fake.csv"),  # binary content
        (b"a,b,c\n", "header_only.csv"),       # no rows
        (b'a,b\n1,"unclosed\n', "broken.csv"),  # malformed quoting
    ],
)
def test_bad_files_raise_readable_errors(raw, name):
    with pytest.raises(ValueError):
        load_csv(raw, name)


def test_oversized_file_rejected(monkeypatch):
    import core.data_processor as dp
    monkeypatch.setattr(dp, "MAX_UPLOAD_BYTES", 10)
    with pytest.raises(ValueError, match="larger"):
        dp.load_csv(b"a,b\n1,2\n3,4\n", "big.csv")


# ---------- profiling ----------
def test_column_kinds(customers):
    assert column_kind(customers["age"]) == NUMERIC
    assert column_kind(customers["plan"]) == CATEGORICAL
    assert column_kind(customers["signup"]) == DATETIME
    assert column_kind(pd.Series([f"free text {i}" for i in range(100)])) == TEXT


def test_profile_counts_missing(customers):
    profile = profile_columns(customers).set_index("Column")
    assert profile.loc["age", "Missing"] == 3
    assert profile.loc["plan", "Distinct values"] == 3


def test_quality_issues_detect_duplicates_and_identical_columns(customers):
    df = pd.concat([customers, customers.head(4)], ignore_index=True)
    df["age_copy"] = df["age"]
    messages = " ".join(i.message for i in dataset_quality_issues(df))
    assert "4 duplicate row" in messages
    assert "identical values" in messages
    assert ("age", "age_copy") in find_identical_columns(df)


# ---------- target / features ----------
def test_infer_problem_type():
    assert infer_problem_type(pd.Series(["a", "b", "a"])) == CLASSIFICATION
    assert infer_problem_type(pd.Series([0, 1, 1, 0])) == CLASSIFICATION
    assert infer_problem_type(pd.Series(np.linspace(0, 10, 100))) == REGRESSION
    assert infer_problem_type(pd.Series(range(500))) == REGRESSION


def test_default_features_exclude_ids_dates_and_explain_why(customers):
    selected, excluded = default_features(customers, "churned")
    assert selected == ["age", "income", "plan"]
    assert set(excluded) == {"customer_id", "signup"}
    assert all(reason for reason in excluded.values())


# ---------- preparation ----------
def test_prepare_keeps_missing_features_for_pipeline(customers):
    prepared = prepare_dataset(customers, "churned", ["age", "income", "plan"], CLASSIFICATION)
    assert prepared.is_valid
    assert len(prepared.data) == len(customers)          # nothing silently dropped
    assert prepared.data["age"].isna().sum() == 3         # filled later, on the training split
    assert prepared.numeric_features == ["age", "income"]
    assert prepared.categorical_features == ["plan"]


def test_prepare_drop_rows_reports_count(customers):
    prepared = prepare_dataset(customers, "churned", ["age", "income"], CLASSIFICATION, MISSING_DROP_ROWS)
    assert prepared.removed_missing_features == 3
    assert len(prepared.data) == len(customers) - 3


def test_rows_with_missing_target_removed_and_reported(customers):
    customers.loc[[0, 1], "churned"] = np.nan
    prepared = prepare_dataset(customers, "churned", ["age"], CLASSIFICATION)
    assert prepared.removed_missing_target == 2
    assert any(i.severity == WARNING and "no target value" in i.message for i in prepared.issues)


def test_target_never_used_as_feature(customers):
    prepared = prepare_dataset(customers, "churned", ["age", "churned"], CLASSIFICATION)
    assert "churned" not in prepared.features


@pytest.mark.parametrize(
    "target, features, problem_type, expected",
    [
        ("missing_col", ["age"], CLASSIFICATION, "does not exist"),
        ("plan", ["age"], REGRESSION, "numeric target"),
        ("churned", [], CLASSIFICATION, "at least one feature"),
        ("churned", ["signup"], CLASSIFICATION, "cannot be used as a feature"),
        (None, ["age"], CLASSIFICATION, "Select a target"),
    ],
)
def test_invalid_configurations_are_errors(customers, target, features, problem_type, expected):
    prepared = prepare_dataset(customers, target, features, problem_type)
    assert not prepared.is_valid
    assert any(i.severity == ERROR and expected in i.message for i in prepared.issues)


def test_single_class_target_is_error(customers):
    customers["churned"] = "no"
    prepared = prepare_dataset(customers, "churned", ["age"], CLASSIFICATION)
    assert not prepared.is_valid


def test_too_few_rows_is_error(customers):
    prepared = prepare_dataset(customers.head(12), "churned", ["age", "income"], CLASSIFICATION)
    assert any("usable row" in i.message for i in prepared.issues if i.severity == ERROR)


def test_imbalanced_classes_warn(customers):
    customers["churned"] = ["yes"] * 5 + ["no"] * (len(customers) - 5)
    prepared = prepare_dataset(customers, "churned", ["age"], CLASSIFICATION)
    assert prepared.is_valid
    assert any("imbalanced" in i.message for i in prepared.issues)


def test_clustering_ignores_target(customers):
    prepared = prepare_dataset(customers, "churned", ["age", "income"], CLUSTERING)
    assert prepared.is_valid and prepared.target is None
    meta = dataset_meta(prepared, "customers.csv", "CSV upload")
    assert meta["problem_type"] == CLUSTERING and meta["rows"] == len(customers)


def test_identifier_detected_even_with_duplicate_rows(customers):
    messy = pd.concat([customers, customers.head(3)], ignore_index=True)
    selected, excluded = default_features(messy, "churned")
    assert "customer_id" in excluded and "customer_id" not in selected


def test_ordinary_integer_feature_not_flagged_as_identifier():
    from core.data_processor import is_identifier_like
    tenure = pd.Series(np.random.default_rng(1).integers(1, 72, 300), name="tenure_months")
    assert not is_identifier_like(tenure)
    assert is_identifier_like(pd.Series(range(1000, 1300), name="order_id").sample(frac=1, random_state=0))
