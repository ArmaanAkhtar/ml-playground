"""Model Comparison: several algorithms, one dataset, one split, fair scoring."""

import pandas as pd
import streamlit as st

from core.comparison import CV_FOLD_OPTIONS, compare_clustering, compare_supervised
from core.evaluator import METRIC_INFO, PRIMARY_METRIC
from core.model_factory import (
    CLASSIFICATION, CLUSTERING, LARGE_DATASET_ROWS, REGRESSION, SLOW_ON_LARGE_DATA, get_algorithm, list_algorithms,
)
from core.model_trainer import MAX_TEST_SIZE, MIN_TEST_SIZE
from visualizations import comparison as charts

PROBLEM_LABELS = {CLASSIFICATION: "Classification", REGRESSION: "Regression", CLUSTERING: "Clustering"}
METRICS = {
    CLASSIFICATION: ["f1", "accuracy", "precision", "recall", "roc_auc"],
    REGRESSION: ["r2", "rmse", "mae", "mse"],
    CLUSTERING: ["silhouette", "davies_bouldin", "adjusted_rand"],
}


def fmt(value) -> str:
    return "n/a" if value is None or pd.isna(value) else f"{value:.4f}"


st.title("Model Comparison")
st.markdown(
    '<p class="mlp-subtitle">Run several algorithms on exactly the same data and split, then see which one wins '
    "and by which measure.</p>",
    unsafe_allow_html=True,
)

data = st.session_state.get("dataset")
meta = st.session_state.get("dataset_meta")
if data is None or meta is None:
    st.info("Load a dataset first. Generate one or upload a CSV in the Dataset Studio.")
    st.page_link("views/dataset_studio.py", label="Go to Dataset Studio")
    st.stop()

fingerprint = (meta["name"], meta["rows"], meta["target"], tuple(meta["features"]))
st.caption(f"Dataset: **{meta['name']}** · {meta['rows']:,} rows · {len(meta['features'])} feature(s)"
           + (f" · target **{meta['target']}**" if meta["target"] else ""))

available = ([meta["problem_type"]] if meta["problem_type"] != CLUSTERING else []) + [CLUSTERING]
problem_type = st.radio("Problem type", available, horizontal=True, format_func=PROBLEM_LABELS.get,
                        key=f"cmp_type_{fingerprint}")

# ---------------------------------------------------------------------------
# Setup
# ---------------------------------------------------------------------------
options = [a.key for a in list_algorithms(problem_type)]
left, right = st.columns([1.4, 1], gap="large")
with left:
    chosen = st.multiselect("Algorithms to compare", options, default=options,
                            format_func=lambda k: get_algorithm(k).name, key=f"cmp_algos_{problem_type}")
    metric = st.selectbox("Rank models by", METRICS[problem_type], format_func=lambda k: METRIC_INFO[k].label,
                          index=METRICS[problem_type].index(PRIMARY_METRIC[problem_type]),
                          key=f"cmp_metric_{problem_type}",
                          help="The best model depends on what matters for your problem. For imbalanced classes, "
                               "F1 or recall usually tells you more than accuracy.")
with right:
    if problem_type == CLUSTERING:
        seed = st.number_input("Random seed", 0, 2**31 - 1, 42, step=1, key="cmp_seed_c")
        test_pct, folds = None, 0
    else:
        test_pct = st.slider("Test set size", int(MIN_TEST_SIZE * 100), int(MAX_TEST_SIZE * 100), 25, 5,
                             format="%d%%", key="cmp_test")
        folds = st.select_slider("Cross-validation folds", CV_FOLD_OPTIONS, value=5, key="cmp_folds",
                                 format_func=lambda f: "Off" if f == 0 else str(f),
                                 help="The training rows are split into this many parts. Each model trains on "
                                      "all but one part and is scored on the part it did not see, in turn. The "
                                      "average is the validation score used for ranking.")
        seed = st.number_input("Random seed", 0, 2**31 - 1, 42, step=1, key="cmp_seed")

st.caption("Every algorithm runs with its default settings, so the comparison is fair. Tune individual models in "
           "the Model Laboratory.")
slow = [get_algorithm(k).name for k in chosen if k in SLOW_ON_LARGE_DATA]
if slow and meta["rows"] > LARGE_DATASET_ROWS and problem_type != CLUSTERING:
    fits = (folds or 0) + 1
    st.warning(f"With {meta['rows']:,} rows, {', '.join(slow)} can take a while: each is trained {fits} time(s) "
               f"({'cross-validation plus the final fit' if folds else 'one fit'}). The whole comparison may "
               "take a few minutes. Fewer folds or a smaller dataset will be faster.")
run = st.button("Run comparison", type="primary", disabled=not chosen)

if run:
    try:
        with st.spinner(f"Training {len(chosen)} model(s)..."):
            if problem_type == CLUSTERING:
                true_labels = (data[meta["target"]] if meta["target"] and meta["problem_type"] == CLASSIFICATION
                               else None)
                result = compare_clustering(data, meta["numeric_features"], meta["categorical_features"], chosen,
                                            int(seed), true_labels)
            else:
                result = compare_supervised(data, meta["target"], meta["numeric_features"],
                                            meta["categorical_features"], problem_type, chosen, test_pct / 100,
                                            int(seed), folds)
    except ValueError as exc:
        st.error(str(exc))
    else:
        st.session_state["comparison"] = {"result": result, "dataset": fingerprint}

stored = st.session_state.get("comparison")
if not stored or stored["dataset"] != fingerprint or stored["result"].problem_type != problem_type:
    st.divider()
    st.markdown('<p class="mlp-muted">Choose algorithms and run the comparison to see results here.</p>',
                unsafe_allow_html=True)
    st.stop()

# ---------------------------------------------------------------------------
# Results
# ---------------------------------------------------------------------------
result = stored["result"]
info = METRIC_INFO[metric]
source = result.ranking_source()
st.divider()
st.subheader("Results")

for s in result.scores:
    if s.error:
        st.warning(f"{s.name} could not be trained: {s.error}")

best = result.best(metric)
tied = result.tied_best(metric)
where = {"validation": "validation ", "test": "test "}.get(source, "")
if best is None:
    st.info(f"No model produced a {info.label} value, so there is no winner for this metric.")
elif len(tied) > 1:
    st.info(f"**No single winner:** {len(tied)} models tie on {where}{info.label} "
            f"({fmt(result.ranking_value(best, metric))}): {', '.join(s.name for s in tied)}. This dataset is too "
            "easy to tell them apart. Try a harder one (for example Moons or Circles with more noise), or rank by "
            "another metric. When scores tie, prefer the simpler or faster model.")
elif source == "validation":
    st.success(
        f"**Best by validation {info.label}: {best.name}** "
        f"({fmt(best.validation_mean[metric])} ± {fmt(best.validation_std[metric])} across "
        f"{result.cv_folds} folds). Its test {info.label} is {fmt(best.test.get(metric))}."
    )
elif source == "test":
    st.success(f"**Best by test {info.label}: {best.name}** ({fmt(best.test.get(metric))}).")
else:
    st.success(f"**Best by {info.label}: {best.name}** ({fmt(best.test.get(metric))}).")

if best is not None and source == "validation":
    st.caption("Models are ranked on cross-validation scores from the training rows. The test set is used once, "
               "as a final independent check, and never to pick the winner; choosing by test score would make "
               "that score optimistic. Small differences (within the ± spread) are not meaningful.")
elif best is not None and source == "test":
    st.warning("Cross-validation is off, so models were ranked on the test set. That is fine for a quick look, "
               "but repeatedly choosing models by test score makes the test score optimistic. Turn on "
               "cross-validation for a fair ranking.")
elif best is not None:
    st.caption("Clustering scores measure how compact and separated the groups are, not whether they are "
               "'right'. Check the cluster maps in the Model Laboratory before trusting a winner.")
direction = "Higher" if info.higher_is_better else "Lower"
st.caption(f"{info.label}: {info.definition} {direction} is better.")

st.plotly_chart(charts.metric_comparison_chart(result, metric), width="stretch")

table = result.to_frame()
ranked = result.ranked(metric) + [m for m in result.scores if m.error]
metric_keys = METRICS[problem_type]
if source == "validation":
    st.markdown(f"**Validation scores** ({result.cv_folds}-fold cross-validation on the training rows: mean ± spread)")
    st.dataframe(pd.DataFrame([
        {"Algorithm": m.name, **{METRIC_INFO[k].label: (f"{fmt(m.validation_mean.get(k))} ± "
                                                         f"{fmt(m.validation_std.get(k))}"
                                                         if m.validation_mean.get(k) is not None else "n/a")
                                 for k in metric_keys}}
        for m in ranked if not m.error
    ]), hide_index=True, width="stretch")
st.markdown("**Test set scores** (final check, one fit on all training rows)" if source != "all rows"
            else "**Scores** (all rows)")
rows = []
for m in ranked:
    if m.error:
        continue
    row = {"Algorithm": m.name, **{METRIC_INFO[k].label: fmt(m.test.get(k)) for k in metric_keys}}
    row.update({k: v for k, v in m.extra.items()})
    row["Training time"] = f"{m.training_seconds * 1000:.1f} ms"
    rows.append(row)
st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
st.caption("Rows are ordered best-first by the ranking metric. The CSV download below contains every number.")

st.plotly_chart(charts.training_time_chart(result), width="stretch")
st.caption("Training time is measured on this computer for a single fit, so expect small differences between "
           "runs.")

with st.expander("How this comparison was run"):
    for note in result.notes:
        st.markdown(f"- {note}")

st.download_button(
    "Download results as CSV",
    data=table.to_csv(index=False).encode("utf-8"),
    file_name=f"comparison_{problem_type}_{meta['name'].lower().removesuffix('.csv').replace(' ', '_')}.csv",
    mime="text/csv",
)
st.caption("The best model depends on the problem and the metric. A slightly less accurate model that is much "
           "faster or easier to explain is often the better choice in practice.")
