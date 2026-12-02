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


def card_text(at, label):
    """Value shown in a text_card with the given label."""
    import re
    for block in at.markdown:
        if f'mlp-card-label">{label}<' in block.value:
            return re.search(r'mlp-card-value">(.*?)</div>', block.value).group(1)
    raise AssertionError(f"No card labelled {label}")


def test_overview_empty_state():
    at = run_app()
    assert at.title[0].value == "Welcome to ML Playground"
    metrics = {m.label: m.value for m in at.metric}
    assert metrics["Saved experiments"] == "0"
    assert metrics["Algorithms in library"] == "14"
    assert card_text(at, "Current dataset") == "None"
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
    assert card_text(at, "Current dataset") == meta["name"]


def _load_generated_dataset(at, shape_label=None):
    at.switch_page("views/dataset_studio.py").run()
    if shape_label:
        at.selectbox[0].select(shape_label).run()
    next(b for b in at.button if b.label == "Generate dataset").click().run()
    assert not at.exception, at.exception


def test_model_lab_without_dataset_points_to_dataset_studio():
    at = run_app()
    at.switch_page("views/model_laboratory.py").run()
    assert not at.exception
    assert any("Load a dataset first" in i.value for i in at.info)


def test_model_lab_train_and_save_classification(isolated_db):
    at = run_app()
    _load_generated_dataset(at)
    at.switch_page("views/model_laboratory.py").run()
    assert not at.exception, at.exception
    next(b for b in at.button if b.label == "Train model").click().run()
    assert not at.exception, at.exception
    labels = [m.label for m in at.metric]
    assert "Accuracy (test)" in labels and "F1-score (test)" in labels
    assert at.session_state["last_trained"]["algorithm"] == "Logistic Regression"

    next(b for b in at.button if b.label == "Save experiment").click().run()
    assert not at.exception, at.exception
    assert any("Saved as experiment #1" in s.value for s in at.success)
    assert ExperimentManager(isolated_db).count() == 1

    at.switch_page("views/overview.py").run()
    metrics = {m.label: m.value for m in at.metric}
    assert metrics["Saved experiments"] == "1"
    assert card_text(at, "Last trained model").startswith("Logistic Regression (F1\u2011score ")


def test_model_lab_every_algorithm_trains_through_the_ui():
    at = run_app()
    _load_generated_dataset(at)
    at.switch_page("views/model_laboratory.py").run()
    algo_box = at.selectbox[0]
    for option in algo_box.options:
        at.selectbox[0].select(option).run()
        next(b for b in at.button if b.label == "Train model").click().run()
        assert not at.exception, (option, at.exception)
        assert not at.error, (option, [e.value for e in at.error])


def test_model_lab_regression_flow():
    at = run_app()
    _load_generated_dataset(at, shape_label="linear_regression")
    at.switch_page("views/model_laboratory.py").run()
    next(b for b in at.button if b.label == "Train model").click().run()
    assert not at.exception, at.exception
    labels = [m.label for m in at.metric]
    assert "R² (test)" in labels and "RMSE (test)" in labels


def test_model_lab_clustering_flow_and_save(isolated_db):
    at = run_app()
    _load_generated_dataset(at)
    at.switch_page("views/model_laboratory.py").run()
    at.radio[0].set_value("clustering").run()
    assert not at.exception, at.exception
    next(b for b in at.button if b.label == "Run clustering").click().run()
    assert not at.exception, at.exception
    assert "Silhouette score" in [m.label for m in at.metric]
    next(b for b in at.button if b.label == "Save experiment").click().run()
    assert any("Saved as experiment" in s.value for s in at.success)
    assert ExperimentManager(isolated_db).list_recent()[0].primary_metric == "silhouette"


def test_model_lab_every_clustering_algorithm_through_ui():
    at = run_app()
    _load_generated_dataset(at)
    at.switch_page("views/model_laboratory.py").run()
    at.radio[0].set_value("clustering").run()
    for option in at.selectbox[0].options:
        at.selectbox[0].select(option).run()
        next(b for b in at.button if b.label == "Run clustering").click().run()
        assert not at.exception, (option, at.exception)
        assert not at.error, (option, [e.value for e in at.error])


def test_model_comparison_page_runs_and_picks_a_winner():
    at = run_app()
    at.switch_page("views/model_comparison.py").run()
    assert any("Load a dataset first" in i.value for i in at.info)
    _load_generated_dataset(at)
    at.switch_page("views/model_comparison.py").run()
    next(b for b in at.button if b.label == "Run comparison").click().run()
    assert not at.exception, at.exception
    assert any("Best by validation F1-score" in s.value for s in at.success) or any(
        "No single winner" in i.value for i in at.info)
    assert len(at.dataframe) == 2 and len(at.dataframe[1].value) == 6


def test_model_comparison_clustering():
    at = run_app()
    _load_generated_dataset(at)
    at.switch_page("views/model_comparison.py").run()
    at.radio[0].set_value("clustering").run()
    next(b for b in at.button if b.label == "Run comparison").click().run()
    assert not at.exception, at.exception
    assert any("Best by Silhouette score" in s.value for s in at.success) or any(
        "No single winner" in i.value for i in at.info)


def _train_and_save(at, name=None):
    at.switch_page("views/model_laboratory.py").run()
    next(b for b in at.button if b.label == "Train model").click().run()
    if name:
        at.text_input[0].set_value(name)
    next(b for b in at.button if b.label == "Save experiment").click().run()
    assert not at.exception, at.exception


def test_lab_offers_model_and_report_downloads():
    at = run_app()
    _load_generated_dataset(at)
    at.switch_page("views/model_laboratory.py").run()
    next(b for b in at.button if b.label == "Train model").click().run()
    assert not at.exception, at.exception
    labels = [d.label for d in at.get("download_button")]
    assert "Trained model (.joblib)" in labels and "Experiment report (.md)" in labels


def test_history_empty_state():
    at = run_app()
    at.switch_page("views/experiment_history.py").run()
    assert not at.exception
    assert any("No experiments saved yet" in i.value for i in at.info)


def test_history_lists_compares_and_deletes(isolated_db):
    at = run_app()
    _load_generated_dataset(at)
    _train_and_save(at, "first run")
    at.switch_page("views/model_laboratory.py").run()
    at.selectbox[0].select("knn_classifier").run()
    _train_and_save(at, "second run")
    assert ExperimentManager(isolated_db).count() == 2

    at.switch_page("views/experiment_history.py").run()
    assert not at.exception, at.exception
    assert len(at.dataframe[0].value) == 2  # experiments table
    assert "Download report (.md)" in [d.label for d in at.get("download_button")]

    ids = [r.id for r in ExperimentManager(isolated_db).list_all()]
    at.multiselect(key="compare_ids").set_value(ids).run()
    assert not at.exception, at.exception
    assert len(at.get("plotly_chart")) >= 1

    delete_button = next(b for b in at.button if b.label == "Delete selected")
    assert delete_button.disabled
    at.multiselect(key="delete_ids").set_value([ids[0]]).run()
    at.checkbox(key="delete_confirm").check().run()
    next(b for b in at.button if b.label == "Delete selected").click().run()
    assert not at.exception, at.exception
    assert ExperimentManager(isolated_db).count() == 1
    assert any("Deleted 1 experiment" in s.value for s in at.success)


def test_learning_center_every_topic_and_algorithm():
    at = run_app()
    at.switch_page("views/learning_center.py").run()
    assert not at.exception, at.exception
    for option in at.selectbox(key="lc_topic").options:
        at.selectbox(key="lc_topic").select(option).run()
        assert not at.exception, (option, at.exception)
    for problem_type in ("classification", "regression", "clustering"):
        at.radio(key="lc_type").set_value(problem_type).run()
        for option in at.selectbox(key=f"lc_algo_{problem_type}").options:
            at.selectbox(key=f"lc_algo_{problem_type}").select(option).run()
            assert not at.exception, (option, at.exception)


def test_expensive_views_are_computed_once_per_trained_model(monkeypatch):
    """Page refreshes must not retrain the 2D boundary model (it can take seconds on big data)."""
    import core.model_trainer as trainer
    calls = []
    real = trainer.boundary_model

    def counting(*args, **kwargs):
        calls.append(args[1:])
        return real(*args, **kwargs)

    monkeypatch.setattr(trainer, "boundary_model", counting)
    at = run_app()
    _load_generated_dataset(at)
    at.switch_page("views/model_laboratory.py").run()
    next(b for b in at.button if b.label == "Train model").click().run()
    assert not at.exception, at.exception
    at.run()
    at.run()
    assert len(calls) == 1
    next(b for b in at.button if b.label == "Train model").click().run()  # a new model gets a new boundary
    assert len(calls) == 2


def test_first_visit_shows_where_to_start():
    at = run_app()
    assert any("New here?" in i.value for i in at.info)
