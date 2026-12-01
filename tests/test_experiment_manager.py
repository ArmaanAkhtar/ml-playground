import pytest

from core.experiment_manager import ExperimentManager, ExperimentRecord


def make_record(**overrides):
    base = dict(
        name="Run",
        problem_type="classification",
        algorithm="logistic_regression",
        dataset_name="moons",
        metrics={"accuracy": 0.9, "f1": 0.88},
        primary_metric="f1",
        higher_is_better=True,
        training_duration=0.12,
        hyperparameters={"C": 1.0},
        dataset_details={"rows": 200},
    )
    base.update(overrides)
    return ExperimentRecord(**base)


@pytest.fixture
def manager(tmp_path):
    return ExperimentManager(tmp_path / "test.db")


def test_empty_database(manager):
    assert manager.count() == 0
    assert manager.list_recent() == []
    assert manager.best_by_problem_type() == {}


def test_save_and_read_back(manager):
    new_id = manager.save(make_record(name="  First  "))
    assert new_id > 0
    [record] = manager.list_recent()
    assert record.name == "First"
    assert record.hyperparameters == {"C": 1.0}
    assert record.metrics["f1"] == pytest.approx(0.88)
    assert record.created_at is not None


def test_persists_across_instances(tmp_path):
    path = tmp_path / "persist.db"
    ExperimentManager(path).save(make_record())
    assert ExperimentManager(path).count() == 1


def test_best_respects_metric_direction(manager):
    manager.save(make_record(name="weak", metrics={"f1": 0.6}))
    manager.save(make_record(name="strong", metrics={"f1": 0.95}))
    manager.save(make_record(name="r-big", problem_type="regression", algorithm="linear_regression",
                             metrics={"rmse": 5.0}, primary_metric="rmse", higher_is_better=False))
    manager.save(make_record(name="r-small", problem_type="regression", algorithm="svr",
                             metrics={"rmse": 1.5}, primary_metric="rmse", higher_is_better=False))
    best = manager.best_by_problem_type()
    assert best["classification"].name == "strong"
    assert best["regression"].name == "r-small"
    assert "clustering" not in best


def test_recent_is_newest_first_and_limited(manager):
    for i in range(7):
        manager.save(make_record(name=f"run {i}"))
    recent = manager.list_recent(limit=5)
    assert len(recent) == 5
    assert recent[0].name == "run 6"


def test_delete(manager):
    new_id = manager.save(make_record())
    assert manager.delete(new_id) is True
    assert manager.delete(new_id) is False
    assert manager.count() == 0


@pytest.mark.parametrize(
    "overrides",
    [
        {"name": "   "},
        {"problem_type": "forecasting"},
        {"metrics": {}},
        {"metrics": {"f1": float("nan")}},
        {"metrics": {"accuracy": 0.9}},  # primary metric f1 missing
        {"training_duration": -1.0},
    ],
)
def test_invalid_records_are_rejected_and_not_saved(manager, overrides):
    with pytest.raises(ValueError):
        manager.save(make_record(**overrides))
    assert manager.count() == 0
