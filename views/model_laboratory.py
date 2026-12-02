"""Model Laboratory: configure, train and evaluate one model at a time."""

import numpy as np
import pandas as pd
import streamlit as st

from core.evaluator import METRIC_INFO, PRIMARY_METRIC, overfitting_note
from core.model_exporter import (
    PREDICTS_NEW_DATA, experiment_report, export_model, model_filename, record_from_result,
)
from core.model_factory import (
    CLASSIFICATION, CLUSTERING, LARGE_DATASET_ROWS, REGRESSION, SLOW_ON_LARGE_DATA, ParamSpec, default_ui_values,
    get_algorithm, list_algorithms,
    ui_to_params,
)
from core.model_trainer import (
    MAX_TEST_SIZE, MIN_TEST_SIZE, boundary_model, fit_curve, train_clustering, train_model,
)
from utils.helpers import format_duration, get_experiment_manager
from visualizations import classification as clf_charts
from visualizations import clustering as clu_charts
from visualizations import regression as reg_charts

PROBLEM_LABELS = {CLASSIFICATION: "Classification", REGRESSION: "Regression", CLUSTERING: "Clustering"}
METRIC_ORDER = {
    CLASSIFICATION: ["accuracy", "precision", "recall", "f1", "roc_auc"],
    REGRESSION: ["mae", "mse", "rmse", "r2"],
    CLUSTERING: ["silhouette", "davies_bouldin", "adjusted_rand"],
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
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


def remember(name: str, *args, compute):
    """Compute once per trained model and reuse on later page refreshes.

    Streamlit re-runs the whole page whenever any control changes, so expensive
    views (2D boundary models, fit curves, PCA, silhouettes) are cached alongside
    the result they belong to and discarded when a new model is trained.
    """
    cache = st.session_state["lab_result"].setdefault("cache", {})
    key = (name, *args)
    if key not in cache:
        cache[key] = compute()
    return cache[key]


def fmt(value) -> str:
    return "n/a" if value is None else f"{value:.4f}"


def metric_row(metrics: dict, keys: list[str], suffix: str) -> None:
    keys = [k for k in keys if k in metrics]
    for col, key in zip(st.columns(len(keys)), keys, strict=True):
        info = METRIC_INFO[key]
        direction = "Higher is better" if info.higher_is_better else "Lower is better"
        col.metric(f"{info.label}{suffix}", fmt(metrics[key]),
                   help=f"{info.definition} {direction}. Range: {info.value_range}.")


# ---------------------------------------------------------------------------
# Result sections
# ---------------------------------------------------------------------------
def show_supervised_results(result, meta: dict) -> None:
    test_eval, train_eval = result.test_evaluation, result.train_evaluation
    st.caption(
        f"Trained in {format_duration(result.training_seconds)} on {len(result.X_train):,} rows, tested on "
        f"{len(result.X_test):,} unseen rows ({'stratified' if result.stratified else 'random'} split, "
        f"seed {result.random_state})."
    )
    warnings_ = [n for n in test_eval.notes if "only one class" in n or "never predicted" in n or "negative" in n]
    for w in warnings_:
        st.warning(w)

    order = METRIC_ORDER[result.problem_type]
    metric_row(test_eval.metrics, order, " (test)")
    primary = PRIMARY_METRIC[result.problem_type]
    fit_note = overfitting_note(train_eval.metrics[primary], test_eval.metrics[primary], primary)
    if fit_note:
        st.info(fit_note)

    with st.expander("What do these numbers mean? (training vs test)"):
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
        st.caption("The test column is the honest score. A training score far above it means the model "
                   "memorised the training rows instead of learning a general pattern.")

    other_notes = [n for n in test_eval.notes + result.notes if n not in warnings_]
    with st.expander("How this model was trained"):
        for note in other_notes:
            st.markdown(f"- {note}")
        st.markdown("**Settings used**")
        st.json({**result.params, "test_size": result.test_size, "random_state": result.random_state})

    st.markdown("#### Charts")
    numeric_used = [c for c in meta["numeric_features"] if c in result.X_train.columns]
    if result.problem_type == CLASSIFICATION:
        show_classification_charts(result, numeric_used)
    else:
        show_regression_charts(result, numeric_used)


def show_classification_charts(result, numeric_used: list[str]) -> None:
    labels = result.classes
    test_eval = result.test_evaluation
    t0, t1, t2, t3, t4 = st.tabs(["Decision boundary", "Confusion matrix", "ROC curve", "Precision-recall",
                                  "Class counts"])
    with t0:
        if len(numeric_used) < 2:
            st.caption("A decision boundary needs at least two numeric features.")
        else:
            c1, c2 = st.columns(2)
            x_feature = c1.selectbox("X axis", numeric_used, index=0, key="db_x")
            y_feature = c2.selectbox("Y axis", numeric_used, index=1, key="db_y")
            if x_feature == y_feature:
                st.caption("Choose two different features.")
            else:
                def build_boundary():
                    bm = boundary_model(result, x_feature, y_feature)
                    title = ("Decision boundary of your model" if bm.is_full_model
                             else f"Decision boundary of a 2-feature model ({x_feature}, {y_feature})")
                    figure = clf_charts.decision_boundary_chart(
                        bm.pipeline, x_feature, y_feature, result.X_test, result.y_test, labels, title)
                    return bm, figure

                try:
                    with st.spinner("Drawing the decision boundary..."):
                        bm, figure = remember("boundary", x_feature, y_feature, compute=build_boundary)
                except ValueError as exc:
                    st.error(str(exc))
                else:
                    st.plotly_chart(figure, width="stretch")
                    if bm.is_full_model:
                        st.caption("The shaded regions show which class the model predicts at every point. "
                                   "Markers are test rows in their true class; crosses are rows the model got "
                                   "wrong.")
                    else:
                        st.warning(
                            f"Your model uses {len(result.X_train.columns)} features, so its real boundary cannot "
                            f"be drawn on a flat chart. This picture comes from a separate copy of the same "
                            f"algorithm and settings, trained on the same rows using only {x_feature} and "
                            f"{y_feature}. Its test accuracy is {bm.test_accuracy:.3f}, compared with "
                            f"{test_eval.metrics['accuracy']:.3f} for your full model."
                        )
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


def show_regression_charts(result, numeric_used: list[str]) -> None:
    t0, t1, t2, t3 = st.tabs(["Regression fit", "Actual vs predicted", "Residuals", "Residual distribution"])
    with t0:
        if not numeric_used:
            st.caption("A fit curve needs at least one numeric feature.")
        else:
            feature = st.selectbox("Feature", numeric_used, key="fit_feature")
            curve, exact = remember("fit", feature, compute=lambda: fit_curve(result, feature))
            st.plotly_chart(reg_charts.fit_chart(result.X_test, result.y_test, curve, feature, exact),
                            width="stretch")
            if exact:
                st.caption("The orange line is the model's prediction for every value of the feature; the dots are "
                           "test rows. Gaps between them are prediction errors.")
            else:
                st.warning(f"Your model uses {len(result.X_train.columns)} features. The orange line shows how its "
                           f"prediction changes with {feature} while every other feature is held at its typical "
                           "training value (median, or most frequent category). It is a slice through the model, "
                           "so the dots, which have varied other features, will not all sit on it.")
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


def show_clustering_results(result, meta: dict) -> None:
    ev = result.evaluation
    st.caption(f"Grouped {len(result.labels):,} rows into {ev.n_clusters} cluster(s) in "
               f"{format_duration(result.training_seconds)} (seed {result.random_state}).")
    if ev.n_clusters is not None and ev.n_clusters < 2:
        st.warning(next(n for n in ev.notes if "cluster was found" in n))
    metric_row(ev.metrics, METRIC_ORDER[CLUSTERING], "")
    if ev.metrics.get("silhouette") is not None:
        st.caption("Silhouette rewards compact, round, well-separated groups. It can prefer K-Means even when the "
                   "true groups are curved (like Moons), so always look at the cluster map too.")
    with st.expander("How the clustering was run"):
        for note in result.notes + [n for n in ev.notes if "cluster was found" not in n]:
            st.markdown(f"- {note}")
        st.markdown("**Settings used**")
        st.json({**result.params, "random_state": result.random_state})

    st.markdown("#### Charts")
    t0, t1, t2 = st.tabs(["Cluster map", "Cluster sizes", "Silhouette analysis"])
    numeric = [c for c in meta["numeric_features"] if c in result.X.columns]
    with t0:
        views = (["Two features"] if len(numeric) >= 2 else []) + (["PCA projection"] if result.X_model.shape[1] > 2
                                                                    or len(numeric) < 2 else [])
        view = st.radio("View", views, horizontal=True, key="cluster_view") if len(views) > 1 else views[0]
        if view == "Two features":
            c1, c2 = st.columns(2)
            x_feature = c1.selectbox("X axis", numeric, index=0, key="cl_x")
            y_feature = c2.selectbox("Y axis", numeric, index=1, key="cl_y")
            centres = clu_charts.centres_in(result.X, x_feature, y_feature, result.labels)
            st.plotly_chart(clu_charts.cluster_scatter(
                result.X[x_feature].to_numpy(), result.X[y_feature].to_numpy(), result.labels, x_feature, y_feature,
                "Clusters", centres), width="stretch")
            extra = (f" The algorithm used {result.X_model.shape[1]} input columns, so clusters that overlap here "
                     "may be separated in other dimensions.") if result.X_model.shape[1] > 2 else ""
            st.caption("Each colour and shape is one cluster; stars mark the average position of each cluster's "
                       "members." + extra)
        else:
            coords, variance = remember("pca", compute=lambda: clu_charts.pca_projection(result.X_model,
                                                                                         result.random_state))
            st.plotly_chart(clu_charts.cluster_scatter(
                coords[:, 0], coords[:, 1], result.labels, f"Principal component 1 ({variance[0]:.0%} of variance)",
                f"Principal component 2 ({variance[1]:.0%} of variance)", "Clusters (PCA projection)"),
                width="stretch")
            st.caption(f"PCA squeezes all {result.X_model.shape[1]} input columns into the two directions with the "
                       f"most spread. Together they keep {sum(variance):.0%} of the variation, so this is an "
                       "approximate view, not the exact space the algorithm worked in.")
    with t1:
        st.plotly_chart(clu_charts.cluster_sizes(result.labels), width="stretch")
        st.caption("Very uneven sizes can mean one cluster is swallowing points that belong elsewhere.")
    with t2:
        if ev.metrics.get("silhouette") is None:
            st.caption("Silhouette analysis needs at least two clusters.")
        else:
            fig, sampled = remember("silhouette", compute=lambda: clu_charts.silhouette_chart(
                result.X_model, result.labels, ev.metrics["silhouette"], result.random_state))
            st.plotly_chart(fig, width="stretch")
            st.caption("Each bar is one point. Long bars to the right = the point sits firmly in its cluster; bars "
                       "below zero = the point is closer to another cluster." +
                       (" A random sample of points is shown." if sampled else ""))


def save_section(result, meta: dict) -> None:
    st.divider()
    st.subheader("3. Save and export")
    with st.form("save_experiment", border=False):
        name = st.text_input("Experiment name", value=f"{result.algorithm_name} on {meta['name']}", max_chars=100)
        save_clicked = st.form_submit_button("Save experiment")

    record = record_from_result(result, meta, name)
    if save_clicked:
        primary = record.primary_metric
        if primary not in record.metrics:
            st.error(f"This run has no {METRIC_INFO[primary].label} value, so it cannot be ranked or saved. "
                     + ("Try settings that produce at least two clusters." if result.problem_type == CLUSTERING
                        else "Try a larger test set."))
        else:
            try:
                experiment_id = get_experiment_manager().save(record)
            except Exception as exc:  # report the real reason; never claim success
                st.error(f"The experiment was not saved: {exc}")
            else:
                st.success(f"Saved as experiment #{experiment_id}. It now appears on the Overview page and in "
                           "Experiment History.")

    st.markdown("**Download**")
    d1, d2 = st.columns(2)
    d1.download_button("Trained model (.joblib)", data=lambda: export_model(result, meta),
                       file_name=model_filename(result), mime="application/octet-stream",
                       help="The full fitted pipeline: missing-value filling, scaling, encoding and the model.")
    d2.download_button("Experiment report (.md)", data=experiment_report(record).encode("utf-8"),
                       file_name=f"report_{result.algorithm_key}.md", mime="text/markdown")
    with st.expander("How to use the downloaded model in Python"):
        if result.problem_type == CLUSTERING and result.algorithm_key not in PREDICTS_NEW_DATA:
            st.caption(f"{result.algorithm_name} cannot assign new points to clusters, so the file is for "
                       "inspection only. K-Means models can label new data.")
        features = list(result.X.columns) if result.problem_type == CLUSTERING else list(result.X_train.columns)
        st.code(
            "import joblib\nimport pandas as pd\n\n"
            f'bundle = joblib.load("{model_filename(result)}")\n'
            'model = bundle["pipeline"]          # preprocessing + model in one object\n\n'
            f"new_data = pd.read_csv(\"new_rows.csv\")  # needs the columns: {', '.join(features[:6])}"
            f"{', ...' if len(features) > 6 else ''}\n"
            'predictions = model.predict(new_data[bundle["features"]])\n',
            language="python",
        )
        st.caption("Raw values go in; the saved pipeline fills gaps, scales and encodes them exactly as during "
                   "training. Only load .joblib files you created or trust, because loading one can run code.")


# ---------------------------------------------------------------------------
# Page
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

st.caption(
    f"Dataset: **{meta['name']}** · {meta['rows']:,} rows · {len(meta['features'])} feature(s)"
    + (f" · target **{meta['target']}**" if meta["target"] else "")
)

available_types = ([meta["problem_type"]] if meta["problem_type"] != CLUSTERING else []) + [CLUSTERING]
problem_type = st.radio("Problem type", available_types, horizontal=True, format_func=PROBLEM_LABELS.get,
                        key=f"ptype_{dataset_fingerprint(meta)}")
if meta["problem_type"] == CLUSTERING:
    st.caption("This dataset has no target column, so only clustering is available. Choose a target in the "
               "Dataset Studio to train a classifier or regressor.")
elif problem_type == CLUSTERING:
    st.caption(f"Clustering ignores the target column '{meta['target']}' and groups rows by their features alone. "
               "Afterwards, the adjusted Rand index shows how well the groups match that target.")
else:
    other = "regression" if problem_type == CLASSIFICATION else "classification"
    st.caption(f"Your target column makes this a {problem_type} problem. To try {other}, choose a different "
               "target in the Dataset Studio.")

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

    if problem_type == CLUSTERING:
        seed = st.number_input("Random seed", 0, 2**31 - 1, 42, step=1,
                               help="Controls the random starting points. Same seed = same clusters.")
        test_pct = None
    else:
        with st.expander("Train/test split"):
            test_pct = st.slider("Test set size", int(MIN_TEST_SIZE * 100), int(MAX_TEST_SIZE * 100), 25, 5,
                                 format="%d%%", help="Share of rows held back to test the model. They are never "
                                                     "used for training or preprocessing.")
            seed = st.number_input("Random seed", 0, 2**31 - 1, 42, step=1,
                                   help="Controls which rows land in the test set and any randomness in the "
                                        "model. Same seed = same result.")
            n_test = int(np.ceil(meta["rows"] * test_pct / 100))
            st.caption(f"{meta['rows'] - n_test:,} rows for training, {n_test:,} rows for testing.")

    if algo_key in SLOW_ON_LARGE_DATA and meta["rows"] > LARGE_DATASET_ROWS:
        st.caption(f"{spec.name} gets slow on large datasets. With {meta['rows']:,} rows, training can take "
                   "around half a minute.")
    train_clicked = st.button("Run clustering" if problem_type == CLUSTERING else "Train model", type="primary")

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

if train_clicked:
    params = ui_to_params(algo_key, ui_values)
    try:
        with st.spinner(f"Running {spec.name}..."):
            if problem_type == CLUSTERING:
                true_labels = (data[meta["target"]] if meta["target"] and meta["problem_type"] == CLASSIFICATION
                               else None)
                result = train_clustering(data, meta["numeric_features"], meta["categorical_features"], algo_key,
                                          params, int(seed), true_labels)
            else:
                result = train_model(data, meta["target"], meta["numeric_features"], meta["categorical_features"],
                                     problem_type, algo_key, params, test_size=test_pct / 100,
                                     random_state=int(seed))
    except ValueError as exc:
        st.error(str(exc))
    else:
        st.session_state["lab_result"] = {"result": result, "dataset": dataset_fingerprint(meta),
                                          "ui_values": dict(ui_values)}
        primary = PRIMARY_METRIC[problem_type]
        metrics = result.evaluation.metrics if problem_type == CLUSTERING else result.test_evaluation.metrics
        st.session_state["last_trained"] = {"algorithm": spec.name,
                                            "metric": f"{METRIC_INFO[primary].label} {fmt(metrics[primary])}"}

stored = st.session_state.get("lab_result")
if (not stored or stored["dataset"] != dataset_fingerprint(meta)
        or stored["result"].problem_type != problem_type):
    st.divider()
    st.markdown('<p class="mlp-muted">Train a model to see its results here.</p>', unsafe_allow_html=True)
    st.stop()

result = stored["result"]
st.divider()
st.subheader(f"2. Results: {result.algorithm_name}")
if stored["ui_values"] != ui_values or result.algorithm_key != algo_key:
    st.caption("You have changed the settings since this run. Click the button above to update the results.")

if result.problem_type == CLUSTERING:
    show_clustering_results(result, meta)
else:
    show_supervised_results(result, meta)
save_section(result, meta)
