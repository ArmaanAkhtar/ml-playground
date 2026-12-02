"""Model Laboratory: configure, train and evaluate one supervised model at a time."""

import numpy as np
import pandas as pd
import streamlit as st

from core.evaluator import METRIC_INFO, PRIMARY_METRIC, overfitting_note
from core.experiment_manager import ExperimentRecord
from core.model_factory import (
    CLASSIFICATION, CLUSTERING, REGRESSION, ParamSpec, default_ui_values, get_algorithm, list_algorithms,
    ui_to_params,
)
from core.model_trainer import MAX_TEST_SIZE, MIN_TEST_SIZE, train_model
from utils.helpers import format_duration, get_experiment_manager
from visualizations import classification as clf_charts
from visualizations import regression as reg_charts

PROBLEM_LABELS = {CLASSIFICATION: "Classification", REGRESSION: "Regression", CLUSTERING: "Clustering"}
METRIC_ORDER = {
    CLASSIFICATION: ["accuracy", "precision", "recall", "f1", "roc_auc"],
    REGRESSION: ["mae", "mse", "rmse", "r2"],
}


def dataset_fingerprint(meta: dict) -> tuple:
    return (meta["name"], meta["rows"], meta["target"], tuple(meta["features"]))


def log_options(low: float, high: float) -> list[float]:
    """Readable log-spaced values (1, 2, 5 per decade) between low and high."""
    values = []
    for exponent in range(int(np.floor(np.log10(low))), int(np.ceil(np.log10(high))) + 1):
        for mantissa in (1, 2, 5):
            value = float(f"{mantissa}e{exponent}")
            if low <= value <= high:
                values.append(value)
    return values


def render_control(param: ParamSpec, key: str):
    """One Streamlit widget for one hyperparameter."""
    if param.kind == "int":
        return st.slider(param.label, int(param.min), int(param.max), int(param.default), int(param.step or 1),
                         help=param.help, key=key)
    if param.kind == "float" and param.log_scale:
        options = log_options(param.min, param.max)
        default = min(options, key=lambda v: abs(np.log10(v) - np.log10(param.default)))
        return st.select_slider(param.label, options=options, value=default, help=param.help, key=key,
                                format_func=lambda v: f"{v:g}")
    if param.kind == "float":
        return st.slider(param.label, float(param.min), float(param.max), float(param.default),
                         float(param.step or 0.01), help=param.help, key=key)
    if param.kind == "bool":
        return st.checkbox(param.label, value=bool(param.default), help=param.help, key=key)
    options = list(param.options)
    return st.selectbox(param.label, options, index=options.index(param.default), help=param.help, key=key)


def fmt(value) -> str:
    return "n/a" if value is None else f"{value:.4f}"


# ---------------------------------------------------------------------------
st.title("Model Laboratory")
st.markdown(
    '<p class="mlp-subtitle">Pick an algorithm, tune its settings, train it, and see how well it does on data '
    "it has never seen.</p>",
    unsafe_allow_html=True,
)

data: pd.DataFrame | None = st.session_state.get("dataset")
meta: dict | None = st.session_state.get("dataset_meta")

if data is None or meta is None:
    st.info("Load a dataset first. Generate one or upload a CSV in the Dataset Studio.")
    st.page_link("views/dataset_studio.py", label="Go to Dataset Studio")
    st.stop()

problem_type = meta["problem_type"]
st.caption(
    f"Dataset: **{meta['name']}** · {meta['rows']:,} rows · {len(meta['features'])} feature(s)"
    + (f" · target **{meta['target']}**" if meta["target"] else "")
)

if problem_type == CLUSTERING:
    st.info("This dataset has no target column, so it can only be used for clustering. Clustering is added in "
            "Phase 4. To train a classifier or regressor now, choose a target column in the Dataset Studio.")
    st.page_link("views/dataset_studio.py", label="Go to Dataset Studio")
    st.stop()

type_col, note_col = st.columns([1, 3])
type_col.metric("Problem type", PROBLEM_LABELS[problem_type])
note_col.caption(
    "The problem type follows from your target column: categories mean classification, numbers mean "
    "regression. You can change it in the Dataset Studio. Clustering arrives in Phase 4."
)

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
algorithms = list_algorithms(problem_type)
config_col, about_col = st.columns([1, 1.15], gap="large")

with config_col:
    st.subheader("1. Configure")
    algo_key = st.selectbox("Algorithm", [a.key for a in algorithms],
                            format_func=lambda k: get_algorithm(k).name, key=f"algo_{problem_type}")
    spec = get_algorithm(algo_key)

    ui_values = default_ui_values(algo_key)
    if spec.params:
        st.markdown("**Parameters**")
        for param in spec.params:
            ui_values[param.name] = render_control(param, key=f"p_{algo_key}_{param.name}")
    else:
        st.caption("This algorithm has no parameters to tune.")

    with st.expander("Train/test split"):
        test_pct = st.slider("Test set size", int(MIN_TEST_SIZE * 100), int(MAX_TEST_SIZE * 100), 25, 5,
                             format="%d%%", help="Share of rows held back to test the model. They are never "
                                                 "used for training or preprocessing.")
        seed = st.number_input("Random seed", 0, 2**31 - 1, 42, step=1,
                               help="Controls which rows land in the test set and any randomness in the "
                                    "model. Same seed = same result.")
        n_test = int(np.ceil(meta["rows"] * test_pct / 100))
        st.caption(f"{meta['rows'] - n_test:,} rows for training, {n_test:,} rows for testing.")

    train_clicked = st.button("Train model", type="primary")

with about_col:
    st.subheader(spec.name)
    st.markdown(spec.summary)
    st.markdown("**How it thinks**")
    st.markdown(spec.intuition)
    if spec.equation:
        st.latex(spec.equation)
    if spec.params:
        st.markdown("**Important parameters**")
        for param in spec.params:
            st.markdown(f"- **{param.label}**: {param.help}")
    if spec.needs_scaling:
        st.caption("This algorithm compares distances or weights across features, so features are standardised "
                   "before training.")

# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------
if train_clicked:
    params = ui_to_params(algo_key, ui_values)
    try:
        with st.spinner(f"Training {spec.name}..."):
            result = train_model(
                data, meta["target"], meta["numeric_features"], meta["categorical_features"], problem_type,
                algo_key, params, test_size=test_pct / 100, random_state=int(seed),
            )
    except ValueError as exc:
        st.error(str(exc))
    else:
        st.session_state["lab_result"] = {"result": result, "dataset": dataset_fingerprint(meta),
                                          "ui_values": dict(ui_values)}
        primary = PRIMARY_METRIC[problem_type]
        st.session_state["last_trained"] = {
            "algorithm": spec.name,
            "metric": f"{METRIC_INFO[primary].label} {fmt(result.test_evaluation.metrics[primary])}",
        }

stored = st.session_state.get("lab_result")
if not stored or stored["dataset"] != dataset_fingerprint(meta):
    st.divider()
    st.markdown('<p class="mlp-muted">Train a model to see its results here.</p>', unsafe_allow_html=True)
    st.stop()

result = stored["result"]
test_eval, train_eval = result.test_evaluation, result.train_evaluation

# ---------------------------------------------------------------------------
# Results
# ---------------------------------------------------------------------------
st.divider()
st.subheader(f"2. Results: {result.algorithm_name}")
st.caption(
    f"Trained in {format_duration(result.training_seconds)} on {len(result.X_train):,} rows, tested on "
    f"{len(result.X_test):,} unseen rows ({'stratified' if result.stratified else 'random'} split, "
    f"seed {result.random_state})."
)
if stored["ui_values"] != ui_values or result.algorithm_key != algo_key:
    st.caption("You have changed the settings since this run. Click **Train model** to update the results.")

notes = test_eval.notes + result.notes
warnings_ = [n for n in test_eval.notes if "only one class" in n or "never predicted" in n or "negative" in n]
for w in warnings_:
    st.warning(w)

order = METRIC_ORDER[result.problem_type]
metric_cols = st.columns(len(order))
for col, key in zip(metric_cols, order):
    info = METRIC_INFO[key]
    direction = "Higher is better" if info.higher_is_better else "Lower is better"
    col.metric(f"{info.label} (test)", fmt(test_eval.metrics[key]),
               help=f"{info.definition} {direction}. Range: {info.value_range}.")

primary = PRIMARY_METRIC[result.problem_type]
fit_note = overfitting_note(train_eval.metrics[primary], test_eval.metrics[primary], primary)
if fit_note:
    st.info(fit_note)

with st.expander("What do these numbers mean? (training vs test)", expanded=False):
    table = pd.DataFrame([
        {
            "Metric": METRIC_INFO[k].label,
            "Training": fmt(train_eval.metrics[k]),
            "Test": fmt(test_eval.metrics[k]),
            "Better when": "Higher" if METRIC_INFO[k].higher_is_better else "Lower",
            "Meaning": METRIC_INFO[k].definition,
        }
        for k in order
    ])
    st.dataframe(table, hide_index=True, width="stretch")
    st.caption("The test column is the honest score. A training score far above it means the model memorised "
               "the training rows instead of learning a general pattern.")

other_notes = [n for n in notes if n not in warnings_]
if other_notes:
    with st.expander("How this model was trained"):
        for note in other_notes:
            st.markdown(f"- {note}")
        st.markdown("**Settings used**")
        st.json({**result.params, "test_size": result.test_size, "random_state": result.random_state})

# ---------------------------------------------------------------------------
# Charts
# ---------------------------------------------------------------------------
st.markdown("#### Charts")
if result.problem_type == CLASSIFICATION:
    labels = result.classes
    t1, t2, t3, t4 = st.tabs(["Confusion matrix", "ROC curve", "Precision-recall", "Class counts"])
    with t1:
        st.plotly_chart(clf_charts.confusion_matrix_chart(test_eval.confusion, labels), width="stretch")
        st.caption("Each row is the true class and each column is the predicted class. The diagonal shows "
                   "correct predictions; everything else is a mistake. Percentages are per row (per true class).")
    can_curve = result.scores is not None and pd.Series(result.y_test).nunique() > 1
    with t2:
        if can_curve:
            st.plotly_chart(clf_charts.roc_chart(result.y_test, result.scores, labels), width="stretch")
            st.caption("The curve shows the trade-off between catching positives and raising false alarms as "
                       "the decision threshold moves. The closer it hugs the top-left corner, the better. The "
                       "dashed line is random guessing.")
        else:
            st.caption("A ROC curve needs model scores and at least two classes in the test set.")
    with t3:
        if can_curve:
            st.plotly_chart(clf_charts.precision_recall_chart(result.y_test, result.scores, labels),
                            width="stretch")
            st.caption("Shows how precision drops as you try to catch more positives (higher recall). This view "
                       "is more informative than ROC when the positive class is rare.")
        else:
            st.caption("A precision-recall curve needs model scores and at least two classes in the test set.")
    with t4:
        st.plotly_chart(clf_charts.actual_vs_predicted_counts(result.y_test, result.y_pred, labels),
                        width="stretch")
        st.caption("If the predicted bars are very different from the actual ones, the model favours some "
                   "classes over others.")
    st.caption("Decision-boundary plots are added in Phase 4.")
else:
    t1, t2, t3 = st.tabs(["Actual vs predicted", "Residuals", "Residual distribution"])
    with t1:
        st.plotly_chart(reg_charts.actual_vs_predicted(result.y_test, result.y_pred), width="stretch")
        st.caption("Each dot is a test row. Dots on the dashed line were predicted perfectly; the further away, "
                   "the bigger the error.")
    with t2:
        st.plotly_chart(reg_charts.residual_plot(result.y_test, result.y_pred), width="stretch")
        st.caption("Residual = actual minus predicted. A good model leaves a shapeless cloud around zero. A curve "
                   "or funnel shape means the model is missing a pattern.")
    with t3:
        st.plotly_chart(reg_charts.residual_distribution(result.y_test, result.y_pred), width="stretch")
        st.caption("Errors should centre on zero. A long tail on one side means the model is often too high "
                   "(or too low) for some rows.")
    st.caption("Regression-fit plots are added in Phase 4.")

# ---------------------------------------------------------------------------
# Save
# ---------------------------------------------------------------------------
st.divider()
st.subheader("3. Save this experiment")
with st.form("save_experiment", border=False):
    name = st.text_input("Experiment name", value=f"{result.algorithm_name} on {meta['name']}", max_chars=100)
    save_clicked = st.form_submit_button("Save experiment")

if save_clicked:
    primary_info = METRIC_INFO[primary]
    record = ExperimentRecord(
        name=name,
        problem_type=result.problem_type,
        algorithm=result.algorithm_key,
        dataset_name=meta["name"],
        metrics=test_eval.finite_metrics(),
        primary_metric=primary,
        higher_is_better=primary_info.higher_is_better,
        training_duration=result.training_seconds,
        hyperparameters={**result.params, "test_size": result.test_size, "random_state": result.random_state},
        dataset_details={
            "source": meta["source"], "rows": meta["rows"], "target": meta["target"],
            "features": meta["features"], "train_rows": len(result.X_train), "test_rows": len(result.X_test),
            "stratified": result.stratified, **({"settings": meta["settings"]} if meta.get("settings") else {}),
        },
    )
    if primary not in record.metrics:
        st.error(f"This run has no {primary_info.label} value, so it cannot be ranked or saved. "
                 "Try a larger test set.")
    else:
        try:
            experiment_id = get_experiment_manager().save(record)
        except Exception as exc:  # report the real reason; never claim success
            st.error(f"The experiment was not saved: {exc}")
        else:
            st.success(f"Saved as experiment #{experiment_id}. It now appears on the Overview page.")
