"""Overview dashboard: real application data or clear empty states, never placeholders."""

import pandas as pd
import streamlit as st

from core.model_factory import CLASSIFICATION, CLUSTERING, REGRESSION, count_by_problem_type, get_algorithm
from utils.helpers import format_duration, format_timestamp, get_experiment_manager

PROBLEM_LABELS = {CLASSIFICATION: "Classification", REGRESSION: "Regression", CLUSTERING: "Clustering"}

MODULES = [
    ("views/dataset_studio.py", "Dataset Studio", "Generate synthetic data or upload a CSV, then explore it."),
    ("views/model_laboratory.py", "Model Laboratory", "Configure, train and evaluate a single algorithm."),
    ("views/model_comparison.py", "Model Comparison", "Run several algorithms on the same split and compare."),
    ("views/learning_center.py", "Learning Center", "Plain-English explanations and the maths behind each model."),
    ("views/experiment_history.py", "Experiment History", "Review, compare, export and delete saved experiments."),
]


def algorithm_label(key: str) -> str:
    try:
        return get_algorithm(key).name
    except ValueError:
        return key  # keep old records readable even if an algorithm is renamed


# ---------- Header ----------
st.title("Welcome to ML Playground")
st.markdown(
    '<p class="mlp-subtitle">Explore datasets, experiment with algorithms, and understand how machines learn.</p>',
    unsafe_allow_html=True,
)

# ---------- Load persisted data ----------
db_error = None
total_experiments, recent, best = 0, [], {}
try:
    manager = get_experiment_manager()
    total_experiments = manager.count()
    recent = manager.list_recent(limit=5)
    best = manager.best_by_problem_type()
except Exception as exc:  # show the problem instead of crashing the dashboard
    db_error = str(exc)

if db_error:
    st.error(f"Could not read the experiment database: {db_error}")

# ---------- Key figures ----------
counts = count_by_problem_type()
dataset_meta = st.session_state.get("dataset_meta")
last_trained = st.session_state.get("last_trained")

col1, col2, col3, col4 = st.columns(4)
col1.metric("Saved experiments", "-" if db_error else total_experiments)
col2.metric(
    "Algorithms in library",
    sum(counts.values()),
    help=" / ".join(f"{PROBLEM_LABELS[k]}: {v}" for k, v in counts.items()),
)
col3.metric("Current dataset", dataset_meta["name"] if dataset_meta else "None")
col4.metric("Last trained model", last_trained["algorithm"] if last_trained else "None yet")

if dataset_meta:
    st.caption(
        f"Dataset: {dataset_meta.get('rows', '?')} rows, {dataset_meta.get('columns', '?')} columns"
        f" - source: {dataset_meta.get('source', 'unknown')}"
    )

st.divider()

# ---------- Best models ----------
st.subheader("Best saved models")
if not best:
    st.markdown(
        '<p class="mlp-muted">No saved experiments yet. Train a model in the Model Laboratory and save it '
        "to see the best result per problem type here.</p>",
        unsafe_allow_html=True,
    )
else:
    best_cols = st.columns(3)
    for col, problem_type in zip(best_cols, PROBLEM_LABELS):
        with col:
            record = best.get(problem_type)
            st.markdown(f"**{PROBLEM_LABELS[problem_type]}**")
            if record is None:
                st.caption("No saved experiments of this type.")
                continue
            direction = "higher is better" if record.higher_is_better else "lower is better"
            st.markdown(algorithm_label(record.algorithm))
            st.caption(
                f"{record.primary_metric} = {record.primary_metric_value:.4f} ({direction})  \n"
                f"Dataset: {record.dataset_name} | Experiment: {record.name}"
            )

# ---------- Recent history ----------
st.subheader("Recent experiments")
if not recent:
    st.markdown(
        '<p class="mlp-muted">Your experiment history is empty. Saved experiments will appear here '
        "with their metrics and training time.</p>",
        unsafe_allow_html=True,
    )
else:
    table = pd.DataFrame(
        [
            {
                "Name": r.name,
                "Date": format_timestamp(r.created_at),
                "Type": PROBLEM_LABELS.get(r.problem_type, r.problem_type),
                "Algorithm": algorithm_label(r.algorithm),
                "Dataset": r.dataset_name,
                "Primary metric": f"{r.primary_metric} = {r.primary_metric_value:.4f}",
                "Training time": format_duration(r.training_duration),
            }
            for r in recent
        ]
    )
    st.dataframe(table, hide_index=True, width="stretch")

st.divider()

# ---------- Navigation ----------
st.subheader("Modules")
nav_cols = st.columns(len(MODULES))
for col, (path, title, description) in zip(nav_cols, MODULES):
    with col:
        st.page_link(path, label=title)
        st.caption(description)
