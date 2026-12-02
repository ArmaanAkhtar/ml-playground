import pytest

from core.data_generator import GENERATORS, TARGET_COLUMN, generate_dataset
from core.model_factory import CLASSIFICATION, REGRESSION


@pytest.mark.parametrize("key", list(GENERATORS))
def test_each_generator_produces_expected_shape(key):
    ds = generate_dataset(key, n_samples=150, n_features=3, n_classes=3, random_state=1)
    spec = GENERATORS[key]
    expected_features = 3 if spec.supports_n_features else 2
    assert ds.data.shape == (150, expected_features + 1)
    assert ds.feature_columns == [f"feature_{i + 1}" for i in range(expected_features)]
    assert ds.problem_type == spec.problem_type
    assert not ds.data.isna().any().any()


def test_same_seed_is_reproducible_and_different_seed_is_not():
    a = generate_dataset("moons", n_samples=100, random_state=7).data
    b = generate_dataset("moons", n_samples=100, random_state=7).data
    c = generate_dataset("moons", n_samples=100, random_state=8).data
    assert a.equals(b)
    assert not a.equals(c)


def test_class_counts():
    assert generate_dataset("blobs", n_samples=200, n_classes=5).data[TARGET_COLUMN].nunique() == 5
    assert generate_dataset("circles", n_samples=200, n_classes=5).data[TARGET_COLUMN].nunique() == 2


def test_target_types():
    assert generate_dataset("blobs").problem_type == CLASSIFICATION
    assert generate_dataset("blobs").data[TARGET_COLUMN].dtype.kind == "i"
    reg = generate_dataset("nonlinear_regression", n_features=1)
    assert reg.problem_type == REGRESSION and reg.data.shape[1] == 2


@pytest.mark.parametrize(
    "kwargs",
    [
        {"key": "unknown"},
        {"key": "moons", "n_samples": 5},
        {"key": "moons", "n_samples": 10**7},
        {"key": "blobs", "n_classes": 1},
        {"key": "blobs", "n_classes": 9},
        {"key": "blobs", "n_features": 1},
        {"key": "blobs", "n_samples": 20, "n_classes": 8},  # fewer than 5 per class
        {"key": "moons", "noise": 3.0},
        {"key": "moons", "n_samples": 100.5},
        {"key": "moons", "random_state": -1},
    ],
)
def test_invalid_settings_raise(kwargs):
    with pytest.raises(ValueError):
        generate_dataset(**kwargs)
