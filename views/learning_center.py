"""Learning Center: beginner-friendly guides to every algorithm and core concept."""

import numpy as np
import streamlit as st

from core.learning_content import ALGORITHM_GUIDES, TOPICS
from core.learning_demos import (
    MAX_DEGREE, cross_validation_demo, gradient_descent_demo, overfitting_demo, regularization_demo, scaling_demo,
)
from core.model_factory import CLASSIFICATION, CLUSTERING, REGRESSION, get_algorithm, list_algorithms
from visualizations import learning as charts

PROBLEM_LABELS = {CLASSIFICATION: "Classification", REGRESSION: "Regression", CLUSTERING: "Clustering"}
PAGE_LABELS = {
    "views/model_laboratory.py": "Try it in the Model Laboratory",
    "views/model_comparison.py": "Compare models in Model Comparison",
}


def bullet_list(items) -> str:
    return "\n".join(f"- {item}" for item in items)


# ---------------------------------------------------------------------------
# Demos
# ---------------------------------------------------------------------------
def demo_overfitting() -> None:
    c1, c2 = st.columns(2)
    degree = c1.slider("Model complexity (polynomial degree)", 1, MAX_DEGREE, 3, key="demo_degree")
    noise = c2.slider("Noise in the data", 0.05, 0.6, 0.25, 0.05, key="demo_noise")
    demo = overfitting_demo(degree, noise)
    st.plotly_chart(charts.overfitting_fit_chart(demo), width="stretch")
    st.plotly_chart(charts.overfitting_error_chart(demo), width="stretch")
    i = degree - 1
    gap = demo.test_rmse[i] - demo.train_rmse[i]
    if degree < demo.best_degree and demo.train_rmse[i] > demo.train_rmse[demo.best_degree - 1] * 1.3:
        verdict = "**Underfitting:** both errors are high, because the curve is too simple to follow the pattern."
    elif gap > demo.train_rmse[i] * 0.6 and degree > demo.best_degree:
        verdict = ("**Overfitting:** training error is low but test error is much higher, because the curve "
                   "bends to hit individual noisy points.")
    else:
        verdict = "**Good fit:** training and test errors are both low and close together."
    st.markdown(f"{verdict} Training RMSE {demo.train_rmse[i]:.3f}, test RMSE {demo.test_rmse[i]:.3f}. "
                f"The lowest test error here is at degree {demo.best_degree}.")


def demo_gradient_descent() -> None:
    c1, c2 = st.columns(2)
    rate = c1.select_slider("Learning rate", [0.001, 0.005, 0.01, 0.05, 0.1, 0.3, 0.6, 1.0], value=0.05,
                            key="demo_lr")
    steps = c2.slider("Steps", 5, 200, 50, 5, key="demo_steps")
    demo = gradient_descent_demo(rate, steps)
    left, right = st.columns(2)
    left.plotly_chart(charts.gradient_descent_chart(demo), width="stretch")
    right.plotly_chart(charts.gradient_descent_fit_chart(demo), width="stretch")
    w, b = demo.weights[-1]
    if demo.diverged:
        st.error(f"The learning rate {rate:g} is too large: every step overshoots and the loss explodes, so "
                 f"training stopped after {len(demo.losses) - 1} steps.")
    elif abs(w - demo.exact_slope) > 0.05 or abs(b - demo.exact_intercept) > 0.05:
        st.warning(f"After {steps} steps the line is y = {w:.2f}x + {b:.2f}, still short of the best possible "
                   f"line (y = {demo.exact_slope:.2f}x + {demo.exact_intercept:.2f}). A larger learning rate or "
                   "more steps would get closer.")
    else:
        st.success(f"Converged: y = {w:.2f}x + {b:.2f}, matching the exact least-squares solution "
                   f"(y = {demo.exact_slope:.2f}x + {demo.exact_intercept:.2f}).")


def demo_scaling() -> None:
    stretch = st.select_slider("Multiply feature_2 by", [1, 10, 100, 1000, 10000], value=1000, key="demo_stretch")
    demo = scaling_demo(float(stretch))
    left, right = st.columns([1.3, 1])
    left.plotly_chart(charts.scaling_data_chart(demo), width="stretch")
    right.plotly_chart(charts.scaling_chart(demo), width="stretch")
    if stretch == 1:
        st.markdown("With no stretch, both features already share a scale, so scaling makes little difference.")
    else:
        st.markdown(f"Stretching feature_2 by {stretch:g} makes it dominate every distance, so KNN effectively "
                    f"ignores feature_1. Accuracy: **{demo.accuracy_raw:.1%}** without scaling, "
                    f"**{demo.accuracy_scaled:.1%}** with it.")


def demo_cross_validation() -> None:
    c1, c2 = st.columns(2)
    folds = c1.slider("Number of folds (k)", 2, 10, 5, key="demo_folds")
    algo = c2.selectbox("Algorithm", [a.key for a in list_algorithms(CLASSIFICATION)],
                        index=2, format_func=lambda k: get_algorithm(k).name, key="demo_cv_algo")
    demo = cross_validation_demo(folds, algo)
    st.plotly_chart(charts.cross_validation_chart(demo), width="stretch")
    singles = demo.single_split_scores
    st.markdown(f"Cross-validation score: **{demo.fold_scores.mean():.3f} ± {demo.fold_scores.std():.3f}**. "
                f"For comparison, ten single random splits of the same data gave anywhere from "
                f"**{singles.min():.2f}** to **{singles.max():.2f}**. One split can be lucky or unlucky; the "
                "average over folds is more trustworthy.")


def demo_regularization() -> None:
    demo = regularization_demo()
    alpha = st.select_slider("Penalty strength alpha", options=[float(f"{a:.3g}") for a in demo.alphas],
                             value=float(f"{demo.alphas[20]:.3g}"), key="demo_alpha")
    st.plotly_chart(charts.regularization_chart(demo, alpha), width="stretch")
    i = int(np.argmin(np.abs(np.log10(demo.alphas) - np.log10(alpha))))
    best = int(np.argmin(demo.test_rmse))
    st.markdown(
        f"Only features 1, 3 and 4 truly matter, and feature 2 is an almost exact copy of feature 1. With almost no "
        f"penalty, the two copies get large opposite weights that cancel out, which is unstable. As alpha grows, "
        f"weights shrink and irrelevant ones fall towards zero; too much penalty shrinks the real effects as well. "
        f"Test RMSE at your alpha: **{demo.test_rmse[i]:.2f}** (best: {demo.test_rmse[best]:.2f} at alpha "
        f"{demo.alphas[best]:.3g})."
    )


DEMOS = {
    "overfitting": demo_overfitting,
    "gradient_descent": demo_gradient_descent,
    "scaling": demo_scaling,
    "cross_validation": demo_cross_validation,
    "regularization": demo_regularization,
}

# ---------------------------------------------------------------------------
# Page
# ---------------------------------------------------------------------------
st.title("Learning Center")
st.markdown('<p class="mlp-subtitle">Understand the science behind the buttons: what each algorithm does, why it '
            "works, and where it goes wrong.</p>", unsafe_allow_html=True)

tab_algorithms, tab_concepts = st.tabs(["Algorithms", "Core concepts"])

with tab_algorithms:
    c1, c2 = st.columns([1, 2])
    problem_type = c1.radio("Problem type", list(PROBLEM_LABELS), format_func=PROBLEM_LABELS.get,
                            key="lc_type")
    algo_key = c2.selectbox("Algorithm", [a.key for a in list_algorithms(problem_type)],
                            format_func=lambda k: get_algorithm(k).name, key=f"lc_algo_{problem_type}")
    spec = get_algorithm(algo_key)
    guide = ALGORITHM_GUIDES[algo_key]

    st.header(spec.name)
    st.markdown(f"#### 1. What is it?\n{guide.what}")
    st.markdown(f"#### 2. What problem does it solve?\n{guide.problem}")
    st.markdown("#### 3. How does it work?\n" + "\n".join(f"{i}. {step}" for i, step in enumerate(guide.how, 1)))
    st.markdown(f"#### 4. Intuition\n{spec.intuition}")
    st.markdown("#### 5. Important equations")
    st.latex(spec.equation)
    for eq in guide.equations:
        st.latex(eq.latex)
        st.caption(eq.meaning)
    left, right = st.columns(2)
    left.markdown("#### 6. Advantages\n" + bullet_list(guide.advantages))
    right.markdown("#### 7. Disadvantages\n" + bullet_list(guide.disadvantages))
    st.markdown("#### 8. Common use cases\n" + bullet_list(guide.use_cases))
    st.markdown(f"#### 9. Practical example\n{guide.example}")
    st.markdown("#### 10. Common mistakes\n" + bullet_list(guide.mistakes))
    if spec.params:
        with st.expander("Settings you can change in the Model Laboratory"):
            st.markdown(bullet_list(f"**{p.label}**: {p.help}" for p in spec.params))
    st.page_link("views/model_laboratory.py", label=f"Try {spec.name} in the Model Laboratory")

with tab_concepts:
    topic_key = st.selectbox("Concept", list(TOPICS), format_func=lambda k: TOPICS[k].title, key="lc_topic")
    topic = TOPICS[topic_key]
    st.header(topic.title)
    st.markdown(f"*{topic.summary}*")
    st.markdown(topic.body)
    for eq in topic.equations:
        st.latex(eq.latex)
        st.caption(eq.meaning)
    if topic.demo:
        st.subheader("Try it")
        DEMOS[topic.demo]()
    for path in topic.related:
        st.page_link(path, label=PAGE_LABELS[path])
