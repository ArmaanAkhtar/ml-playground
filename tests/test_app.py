"""Smoke tests: every page renders without exceptions, empty and with data."""

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from core.experiment_manager import ExperimentManager, ExperimentRecord

ROOT = Path(__file__).resolve().parent.parent
PAGES = sorted((ROOT / "views").glob("*.py"))


@pytest.fixture(autouse=True)
def isolated_db(tmp_path, monkeypatch):
    db = tmp_path / "app.db"
    monkeypatch.setenv("ML_PLAYGROUND_DB", str(db))
    return db


def run_app():
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30)
    at.run()
    assert not at.exception, at.exception
    return at


def test_overview_empty_state():
    at = run_app()
    assert at.title[0].value == "Welcome to ML Playground"
    metrics = {m.label: m.value for m in at.metric}
    assert metrics["Saved experiments"] == "0"
    assert metrics["Algorithms in library"] == "14"
    assert metrics["Current dataset"] == "None"
    assert not at.error


def test_overview_shows_real_saved_data(isolated_db):
    ExperimentManager(isolated_db).save(
        ExperimentRecord(
            name="Moons baseline", problem_type="classification", algorithm="svm_classifier",
            dataset_name="moons", metrics={"f1": 0.91}, primary_metric="f1",
            higher_is_better=True, training_duration=0.05,
        )
    )
    at = run_app()
    metrics = {m.label: m.value for m in at.metric}
    assert metrics["Saved experiments"] == "1"
    assert len(at.dataframe) == 1
    assert at.dataframe[0].value.iloc[0]["Name"] == "Moons baseline"


@pytest.mark.parametrize("page", PAGES, ids=lambda p: p.stem)
def test_every_page_renders(page):
    at = run_app()
    at.switch_page(f"views/{page.name}").run()
    assert not at.exception, at.exception
    assert at.title, f"{page.name} rendered no title"


def test_dataset_studio_generate_flow_updates_overview():
    at = run_app()
    at.switch_page("views/dataset_studio.py").run()
    assert not at.exception
    generate = next(b for b in at.button if b.label == "Generate dataset")
    generate.click().run()
    assert not at.exception, at.exception
    assert at.session_state["dataset"] is not None
    meta = at.session_state["dataset_meta"]
    assert meta["rows"] == 300 and meta["target"] == "target"
    assert any("Generated 300 rows" in s.value for s in at.success)

    at.switch_page("views/overview.py").run()
    metrics = {m.label: m.value for m in at.metric}
    assert metrics["Current dataset"] == meta["name"]
