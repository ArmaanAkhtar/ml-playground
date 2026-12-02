"""Dataset Studio: generate or upload a dataset, check its quality, and explore it."""

import pandas as pd
import streamlit as st

from core.data_generator import (
    GENERATORS, MAX_CLASSES, MAX_FEATURES, MAX_SAMPLES, MIN_SAMPLES, TARGET_COLUMN, generate_dataset,
)
from core.data_processor import (
    MISSING_DROP_ROWS, MISSING_IMPUTE, NUMERIC, dataset_meta, dataset_quality_issues, default_features,
    infer_problem_type, load_csv, prepare_dataset, profile_columns,
)
from core.model_factory import CLASSIFICATION, CLUSTERING, REGRESSION
from utils.helpers import render_issues
from visualizations import dataset as charts

NO_TARGET = "(no target: clustering only)"
PROBLEM_LABELS = {CLASSIFICATION: "Classification", REGRESSION: "Regression", CLUSTERING: "Clustering"}


def activate(prepared, name: str, source: str, extra: dict | None = None) -> None:
    st.session_state["dataset"] = prepared.data
    st.session_state["dataset_meta"] = dataset_meta(prepared, name, source, extra)


st.title("Dataset Studio")
st.markdown(
    '<p class="mlp-subtitle">Generate a synthetic dataset or upload your own CSV, check its quality, '
    "and explore it before training a model.</p>",
    unsafe_allow_html=True,
)

tab_generate, tab_upload = st.tabs(["Generate a dataset", "Upload a CSV"])

# =====================================================================
# Generate
# =====================================================================
with tab_generate:
    keys = list(GENERATORS)
    left, right = st.columns([1, 1.3], gap="large")
    with left:
        gen_key = st.selectbox(
            "Dataset shape", keys,
            format_func=lambda k: f"{GENERATORS[k].name}  ({PROBLEM_LABELS[GENERATORS[k].problem_type]})",
        )
        spec = GENERATORS[gen_key]
        st.caption(spec.description)
    with right:
        with st.form("generate_form", border=False):
            c1, c2 = st.columns(2)
            n_samples = c1.number_input("Number of samples", MIN_SAMPLES, MAX_SAMPLES, 300, step=50)
            seed = c2.number_input("Random seed", 0, 2**31 - 1, 42, step=1,
                                   help="The same seed always produces the same dataset.")
            c3, c4 = st.columns(2)
            if spec.supports_n_features:
                min_f = 1 if spec.problem_type == REGRESSION else 2
                n_features = c3.number_input("Number of features", min_f, MAX_FEATURES, 2, step=1)
            else:
                n_features = 2
                c3.number_input("Number of features", value=2, disabled=True,
                                help=f"{spec.name} is always two-dimensional.")
            if spec.supports_n_classes:
                n_classes = c4.number_input("Number of classes", 2, MAX_CLASSES, 3, step=1)
            elif spec.problem_type == CLASSIFICATION:
                n_classes = 2
                c4.number_input("Number of classes", value=2, disabled=True,
                                help=f"{spec.name} always has two classes.")
            else:
                n_classes = 0
            low, high = spec.noise_range
            noise = st.slider(spec.noise_label, float(low), float(high), float(spec.default_noise),
                              step=(high - low) / 100)
            submitted = st.form_submit_button("Generate dataset", type="primary")

    if submitted:
        try:
            generated = generate_dataset(gen_key, int(n_samples), int(n_features), int(n_classes), noise, int(seed))
            prepared = prepare_dataset(generated.data, TARGET_COLUMN, generated.feature_columns,
                                       generated.problem_type)
            if not prepared.is_valid:
                render_issues(prepared.issues)
            else:
                activate(prepared, generated.name, f"Synthetic: {spec.name}", {"settings": generated.settings})
                st.success(f"Generated {len(prepared.data)} rows. The dataset is ready below.")
        except ValueError as exc:
            st.error(str(exc))

# =====================================================================
# Upload
# =====================================================================
with tab_upload:
    uploaded = st.file_uploader(
        "Choose a CSV file", type=["csv"],
        help="Comma, semicolon or tab separated, with a header row. Maximum 25 MB.",
    )

    if uploaded is None:
        st.session_state.pop("upload", None)
        st.caption("Files are only read as data. Nothing in them is executed, and nothing is stored on disk.")
    else:
        upload_id = (uploaded.name, uploaded.size)
        current = st.session_state.get("upload")
        if current is None or current["id"] != upload_id:
            try:
                loaded = load_csv(uploaded.getvalue(), uploaded.name)
                st.session_state["upload"] = {"id": upload_id, "name": uploaded.name, "data": loaded.data,
                                              "issues": loaded.issues, "error": None}
            except ValueError as exc:
                st.session_state["upload"] = {"id": upload_id, "name": uploaded.name, "error": str(exc)}
        current = st.session_state["upload"]

        if current["error"]:
            st.error(current["error"])
        else:
            raw: pd.DataFrame = current["data"]
            render_issues(current["issues"])

            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Rows", f"{len(raw):,}")
            m2.metric("Columns", raw.shape[1])
            m3.metric("Missing values", f"{int(raw.isna().sum().sum()):,}")
            m4.metric("Duplicate rows", f"{int(raw.duplicated().sum()):,}")

            st.markdown("**Preview (first 10 rows)**")
            st.dataframe(raw.head(10), width="stretch")

            with st.expander("Columns, types and missing values", expanded=True):
                st.dataframe(profile_columns(raw), hide_index=True, width="stretch")
            with st.expander("Statistical summary of numeric columns"):
                numeric = raw.select_dtypes("number")
                if numeric.empty:
                    st.caption("There are no numeric columns.")
                else:
                    st.dataframe(numeric.describe().T.round(4), width="stretch")

            quality = dataset_quality_issues(raw)
            if quality:
                st.markdown("**Data quality checks**")
                render_issues(quality)

            st.subheader("Set up for modelling")
            target_choice = st.selectbox(
                "Target column (what the model should predict)",
                [NO_TARGET] + list(raw.columns),
                index=len(raw.columns),  # last column is a common convention
                key=f"target_{upload_id}",
            )
            target = None if target_choice == NO_TARGET else target_choice

            if target is None:
                problem_type = CLUSTERING
                st.caption("Without a target, the dataset can only be used for clustering.")
            else:
                suggested = infer_problem_type(raw[target])
                options = [CLASSIFICATION, REGRESSION]
                problem_type = st.radio(
                    "Problem type", options, index=options.index(suggested), horizontal=True,
                    format_func=lambda p: PROBLEM_LABELS[p] + (" (suggested)" if p == suggested else ""),
                    key=f"ptype_{upload_id}_{target}",
                )

            proposed, excluded = default_features(raw, target)
            selectable = [c for c in raw.columns if c != target]
            features = st.multiselect("Feature columns (inputs to the model)", selectable, default=proposed,
                                      key=f"features_{upload_id}_{target}")
            if excluded:
                with st.expander(f"{len(excluded)} column(s) not selected by default, and why"):
                    st.dataframe(pd.DataFrame({"Column": list(excluded), "Reason": list(excluded.values())}),
                                 hide_index=True, width="stretch")
                    st.caption("You can still add identifier-like or constant columns manually. Text and date "
                               "columns are not supported as model inputs.")

            selected_cols = features + ([target] if target else [])
            missing_in_selection = int(raw[selected_cols].isna().sum().sum()) if selected_cols else 0
            missing_strategy = MISSING_IMPUTE
            if missing_in_selection:
                missing_strategy = st.radio(
                    "Missing values in the selected columns",
                    [MISSING_IMPUTE, MISSING_DROP_ROWS],
                    format_func=lambda s: {
                        MISSING_IMPUTE: "Fill them during training (recommended; nothing is deleted)",
                        MISSING_DROP_ROWS: "Remove rows that have missing feature values",
                    }[s],
                    key=f"missing_{upload_id}",
                )
            remove_dups = False
            if selected_cols and raw[selected_cols].duplicated().any():
                remove_dups = st.checkbox("Remove duplicate rows", value=False, key=f"dups_{upload_id}",
                                          help="Duplicates can appear in both training and test sets, which "
                                               "inflates test scores.")

            if st.button("Use this dataset", type="primary", key=f"use_{upload_id}"):
                prepared = prepare_dataset(raw, target, features, problem_type, missing_strategy, remove_dups)
                render_issues(prepared.issues)
                if prepared.is_valid:
                    activate(prepared, current["name"], f"CSV upload: {current['name']}")
                    st.success(f"Dataset ready: {len(prepared.data):,} rows and {len(prepared.features)} "
                               "feature(s). Explore it below.")

# =====================================================================
# Active dataset
# =====================================================================
data: pd.DataFrame | None = st.session_state.get("dataset")
meta: dict | None = st.session_state.get("dataset_meta")

st.divider()
if data is None or meta is None:
    st.subheader("Active dataset")
    st.markdown('<p class="mlp-muted">No dataset is loaded yet. Generate one or upload a CSV above.</p>',
                unsafe_allow_html=True)
    st.stop()

target = meta["target"]
features = meta["features"]
is_classification = meta["problem_type"] == CLASSIFICATION

head_left, head_right = st.columns([4, 1])
head_left.subheader(f"Active dataset: {meta['name']}")
if head_right.button("Clear dataset"):
    st.session_state["dataset"] = None
    st.session_state["dataset_meta"] = None
    st.rerun()

a, b, c, d = st.columns(4)
a.metric("Rows", f"{meta['rows']:,}")
b.metric("Features", len(features))
c.metric("Target", target or "None")
d.metric("Problem type", PROBLEM_LABELS[meta["problem_type"]])

removed = meta["removed_rows"]
removed_parts = [f"{n} {label}" for label, n in [
    ("with a missing target", removed["missing_target"]),
    ("with missing feature values", removed["missing_features"]),
    ("duplicates", removed["duplicates"]),
] if n]
if removed_parts:
    st.caption("Rows removed: " + ", ".join(removed_parts) + ".")
if meta["categorical_features"]:
    st.caption(f"Categorical features ({', '.join(meta['categorical_features'])}) will be one-hot encoded "
               "during training.")

view_tab, chart_tab, download_tab = st.tabs(["Data", "Visualise", "Download"])

with view_tab:
    st.dataframe(data.head(200), width="stretch")
    st.caption(f"Showing the first {min(200, len(data))} of {len(data):,} rows.")
    numeric = data.select_dtypes("number")
    if not numeric.empty:
        st.markdown("**Statistical summary**")
        st.dataframe(numeric.describe().T.round(4), width="stretch")

with chart_tab:
    numeric_features = [f for f in meta["numeric_features"] if pd.api.types.is_numeric_dtype(data[f])]

    if target:
        st.plotly_chart(charts.target_distribution(data, target, is_classification), width="stretch")
        if is_classification:
            st.caption("Uneven bars mean imbalanced classes: accuracy alone can then be misleading.")

    st.markdown("#### Scatter plot")
    if len(numeric_features) < 2:
        st.caption("A scatter plot needs at least two numeric features.")
    else:
        s1, s2 = st.columns(2)
        x_col = s1.selectbox("X axis", numeric_features, index=0)
        y_col = s2.selectbox("Y axis", numeric_features, index=1)
        fig, _ = charts.scatter_plot(data, x_col, y_col, color_by=target, color_is_categorical=is_classification)
        st.plotly_chart(fig, width="stretch")
        if len(numeric_features) > 2:
            st.caption(f"This view shows 2 of {len(numeric_features)} numeric features. Points that overlap "
                       "here may still be separated by the other features.")

    st.markdown("#### Histogram")
    hist_options = numeric_features + ([target] if target and not is_classification else [])
    if hist_options:
        h1, h2 = st.columns([3, 1])
        hist_col = h1.selectbox("Column", hist_options)
        bins = h2.slider("Bins", 5, 100, 30)
        st.plotly_chart(charts.histogram(data, hist_col, bins), width="stretch")
    for cat in meta["categorical_features"]:
        st.plotly_chart(charts.category_bars(data, cat), width="stretch")

    st.markdown("#### Correlation heatmap")
    heatmap, note = charts.correlation_heatmap(data[numeric_features + ([target] if target and not
                                                                          is_classification else [])])
    if heatmap is None:
        st.caption(note)
    else:
        st.plotly_chart(heatmap, width="stretch")
        st.caption("Values near +1 or -1 mean two columns move together (or opposite). Strongly correlated "
                   "features carry overlapping information. Correlation measures straight-line relationships "
                   "only." + (f" {note}" if note else ""))

    st.markdown("#### Feature distributions")
    if numeric_features:
        chosen = st.multiselect("Features", numeric_features, default=numeric_features[:8], max_selections=12)
        if chosen:
            st.plotly_chart(
                charts.feature_distributions(data, chosen, group_by=target if is_classification else None),
                width="stretch",
            )
            st.caption("Each box spans the middle 50% of values; the line inside is the median. Values are "
                       "standardised so features with different units share one axis.")
    else:
        st.caption("There are no numeric features to summarise.")

with download_tab:
    file_stem = meta["name"].lower().replace(" (synthetic)", "").replace(" ", "_").removesuffix(".csv")
    st.download_button(
        "Download dataset as CSV",
        data=data.to_csv(index=False).encode("utf-8"),
        file_name=f"{file_stem}_prepared.csv",
        mime="text/csv",
    )
    st.caption("Exports exactly the rows and columns that will be used for training.")
    if meta.get("settings"):
        st.markdown("**Generation settings** (use these to recreate the same dataset)")
        st.json(meta["settings"])
