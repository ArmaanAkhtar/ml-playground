"""Experiment History: browse, compare, export and delete saved experiments."""

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from core.evaluator import METRIC_INFO
from core.model_exporter import experiment_report, experiments_table
from core.model_factory import CLASSIFICATION, CLUSTERING, REGRESSION, get_algorithm
from utils.helpers import format_duration, format_timestamp, get_experiment_manager
from visualizations.dataset import CATEGORICAL, _layout

PROBLEM_LABELS = {CLASSIFICATION: "Classification", REGRESSION: "Regression", CLUSTERING: "Clustering"}
ALL = "All"


def algorithm_name(key: str) -> str:
    try:
        return get_algorithm(key).name
    except ValueError:
        return key


def label(record) -> str:
    return f"#{record.id}: {record.name}"


st.title("Experiment History")
st.markdown('<p class="mlp-subtitle">Every experiment you saved, with its settings and scores. Compare runs, '
            "export reports, and clean up old attempts.</p>", unsafe_allow_html=True)

try:
    manager = get_experiment_manager()
    records = manager.list_all()
except Exception as exc:
    st.error(f"Could not read the experiment database: {exc}")
    st.stop()

flash = st.session_state.pop("history_flash", None)
if flash:
    st.success(flash)

if not records:
    st.info("No experiments saved yet. Train a model in the Model Laboratory and click **Save experiment**.")
    st.page_link("views/model_laboratory.py", label="Go to Model Laboratory")
    st.stop()

# ---------------------------------------------------------------------------
# Filters and table
# ---------------------------------------------------------------------------
f1, f2, f3 = st.columns([1, 1, 1.4])
types = [ALL] + [t for t in PROBLEM_LABELS if any(r.problem_type == t for r in records)]
type_filter = f1.selectbox("Problem type", types, format_func=lambda t: PROBLEM_LABELS.get(t, t))
datasets = [ALL] + sorted({r.dataset_name for r in records})
dataset_filter = f2.selectbox("Dataset", datasets)
search = f3.text_input("Search by name or algorithm", placeholder="e.g. forest")

shown = [
    r for r in records
    if (type_filter == ALL or r.problem_type == type_filter)
    and (dataset_filter == ALL or r.dataset_name == dataset_filter)
    and (not search or search.lower() in r.name.lower() or search.lower() in algorithm_name(r.algorithm).lower())
]
st.caption(f"Showing {len(shown)} of {len(records)} experiment(s), newest first.")

if not shown:
    st.markdown('<p class="mlp-muted">No experiments match these filters.</p>', unsafe_allow_html=True)
    st.stop()

st.dataframe(pd.DataFrame([
    {
        "ID": r.id, "Name": r.name, "Saved": format_timestamp(r.created_at),
        "Type": PROBLEM_LABELS.get(r.problem_type, r.problem_type), "Algorithm": algorithm_name(r.algorithm),
        "Dataset": r.dataset_name,
        "Primary metric": f"{METRIC_INFO[r.primary_metric].label} = {r.primary_metric_value:.4f}"
        if r.primary_metric in METRIC_INFO else f"{r.primary_metric} = {r.primary_metric_value:.4f}",
        "Training time": format_duration(r.training_duration),
    }
    for r in shown
]), hide_index=True, width="stretch")

st.download_button("Download these experiments as CSV",
                   data=experiments_table(shown).to_csv(index=False).encode("utf-8"),
                   file_name="experiments.csv", mime="text/csv")

by_id = {r.id: r for r in shown}
tab_details, tab_compare, tab_delete = st.tabs(["Details and report", "Compare", "Delete"])

# ---------------------------------------------------------------------------
# Details
# ---------------------------------------------------------------------------
with tab_details:
    chosen_id = st.selectbox("Experiment", list(by_id), format_func=lambda i: label(by_id[i]), key="detail_id")
    record = by_id[chosen_id]
    c1, c2, c3 = st.columns(3)
    c1.markdown(f"**Algorithm**  \n{algorithm_name(record.algorithm)}")
    c2.markdown(f"**Dataset**  \n{record.dataset_name}")
    c3.markdown(f"**Saved**  \n{format_timestamp(record.created_at)}")

    measured = "all rows" if record.problem_type == CLUSTERING else "the held-out test set"
    st.markdown(f"**Scores** (measured on {measured})")
    st.dataframe(pd.DataFrame([
        {"Metric": METRIC_INFO[k].label if k in METRIC_INFO else k, "Value": round(v, 4),
         "Better when": ("Higher" if METRIC_INFO[k].higher_is_better else "Lower") if k in METRIC_INFO else ""}
        for k, v in record.metrics.items()
    ]), hide_index=True, width="stretch")
    s1, s2 = st.columns(2)
    with s1:
        st.markdown("**Settings**")
        st.dataframe(pd.DataFrame([
            {"Setting": k, "Value": "None (no limit)" if v is None else str(v)}
            for k, v in record.hyperparameters.items()
        ]), hide_index=True, width="stretch")
    with s2:
        st.markdown("**Dataset details**")
        st.json(record.dataset_details)
    st.download_button("Download report (.md)", data=experiment_report(record).encode("utf-8"),
                       file_name=f"experiment_{record.id}_report.md", mime="text/markdown", key="report_dl")

# ---------------------------------------------------------------------------
# Compare
# ---------------------------------------------------------------------------
with tab_compare:
    st.caption("Pick two or more experiments of the same problem type. Scores are only truly comparable when the "
               "experiments used the same dataset.")
    compare_ids = st.multiselect("Experiments to compare", [r.id for r in shown],
                                 format_func=lambda i: label(by_id[i]), key="compare_ids")
    selected = [by_id[i] for i in compare_ids]
    if len(selected) < 2:
        st.markdown('<p class="mlp-muted">Select at least two experiments.</p>', unsafe_allow_html=True)
    elif len({r.problem_type for r in selected}) > 1:
        st.warning("These experiments are different problem types, so their metrics measure different things. "
                   "Choose experiments of a single type.")
    else:
        if len({r.dataset_name for r in selected}) > 1:
            st.warning("These experiments used different datasets. A higher score on an easier dataset does not "
                       "mean a better algorithm.")
        metric_keys = [k for k in METRIC_INFO if all(k in r.metrics for r in selected)]
        table = pd.DataFrame([
            {"Experiment": label(r), "Algorithm": algorithm_name(r.algorithm), "Dataset": r.dataset_name,
             **{METRIC_INFO[k].label: round(r.metrics[k], 4) for k in metric_keys},
             "Training time": format_duration(r.training_duration)}
            for r in selected
        ])
        st.dataframe(table, hide_index=True, width="stretch")
        if metric_keys:
            metric = st.selectbox("Chart metric", metric_keys, format_func=lambda k: METRIC_INFO[k].label,
                                  key="compare_metric")
            info = METRIC_INFO[metric]
            ordered = sorted(selected, key=lambda r: r.metrics[metric], reverse=not info.higher_is_better)
            fig = go.Figure(go.Bar(
                y=[label(r) for r in ordered], x=[r.metrics[metric] for r in ordered], orientation="h",
                marker=dict(color=CATEGORICAL[0]), hovertemplate="%{y}<br>%{x:.4f}<extra></extra>",
            ))
            fig.update_xaxes(title_text=f"{info.label} ({'higher' if info.higher_is_better else 'lower'} is better)")
            fig.update_yaxes(showgrid=False)
            _layout(fig, f"{info.label} by experiment (best at the top)", height=max(260, 90 + 50 * len(ordered)))
            fig.update_layout(bargap=0.35)
            st.plotly_chart(fig, width="stretch")
        st.download_button("Download this comparison as CSV", data=table.to_csv(index=False).encode("utf-8"),
                           file_name="experiment_comparison.csv", mime="text/csv")

# ---------------------------------------------------------------------------
# Delete
# ---------------------------------------------------------------------------
with tab_delete:
    delete_ids = st.multiselect("Experiments to delete", [r.id for r in shown],
                                format_func=lambda i: label(by_id[i]), key="delete_ids")
    confirm = st.checkbox("I understand that deleted experiments cannot be recovered", key="delete_confirm")
    if st.button("Delete selected", type="primary", disabled=not (delete_ids and confirm)):
        deleted, missing = [], []
        for experiment_id in delete_ids:
            try:
                (deleted if manager.delete(experiment_id) else missing).append(experiment_id)
            except Exception as exc:
                st.error(f"Experiment #{experiment_id} could not be deleted: {exc}")
        if deleted:
            st.session_state["history_flash"] = f"Deleted {len(deleted)} experiment(s): " + ", ".join(
                f"#{i}" for i in deleted) + "."
        if missing:
            st.warning("Already gone: " + ", ".join(f"#{i}" for i in missing))
        for key in ("delete_ids", "delete_confirm", "compare_ids"):
            st.session_state.pop(key, None)
        if deleted:
            st.rerun()
