"""Charts for the Learning Center demos."""

from __future__ import annotations

import numpy as np
import plotly.graph_objects as go

from core.learning_demos import (
    CrossValidationDemo, GradientDescentDemo, OverfittingDemo, RegularizationDemo, ScalingDemo,
)
from visualizations.dataset import CATEGORICAL, OTHER_COLOR, PRIMARY, SYMBOLS, _layout

REFERENCE = dict(color="#9c9c9c", width=1.5, dash="dash")


def overfitting_fit_chart(demo: OverfittingDemo) -> go.Figure:
    fig = go.Figure([
        go.Scatter(x=demo.grid, y=demo.truth, mode="lines", line=REFERENCE, name="True pattern",
                   hoverinfo="skip"),
        go.Scatter(x=demo.x_train, y=demo.y_train, mode="markers", name="Training points",
                   marker=dict(size=9, color=CATEGORICAL[0], line=dict(width=1, color="#ffffff"))),
        go.Scatter(x=demo.x_test, y=demo.y_test, mode="markers", name="Test points",
                   marker=dict(size=9, color=CATEGORICAL[1], symbol="square", line=dict(width=1, color="#ffffff"))),
        go.Scatter(x=demo.grid, y=demo.fitted, mode="lines", name=f"Model (degree {demo.degree})",
                   line=dict(color="#191919", width=2.5)),
    ])
    fig.update_xaxes(title_text="x")
    fig.update_yaxes(title_text="y", range=[-2.2, 2.2])
    return _layout(fig, f"Polynomial of degree {demo.degree} fitted to the training points", height=400)


def overfitting_error_chart(demo: OverfittingDemo) -> go.Figure:
    fig = go.Figure([
        go.Scatter(x=demo.degrees, y=demo.train_rmse, mode="lines+markers", name="Training error",
                   line=dict(color=CATEGORICAL[0], width=2), marker=dict(size=7)),
        go.Scatter(x=demo.degrees, y=demo.test_rmse, mode="lines+markers", name="Test error",
                   line=dict(color=CATEGORICAL[1], width=2), marker=dict(size=7, symbol="square")),
    ])
    fig.add_vline(x=demo.degree, line=dict(color="#191919", width=1.5, dash="dot"),
                  annotation_text="your degree", annotation_position="top")
    fig.update_xaxes(title_text="Polynomial degree (model complexity)", dtick=1)
    fig.update_yaxes(title_text="RMSE (lower is better)", type="log")
    return _layout(fig, "Error vs complexity", height=380)


def gradient_descent_chart(demo: GradientDescentDemo) -> go.Figure:
    steps = np.arange(len(demo.losses))
    fig = go.Figure(go.Scatter(x=steps, y=demo.losses, mode="lines+markers", name="Loss",
                               line=dict(color=PRIMARY, width=2), marker=dict(size=5),
                               hovertemplate="Step %{x}<br>Loss (MSE): %{y:.4g}<extra></extra>"))
    fig.update_xaxes(title_text="Step")
    fig.update_yaxes(title_text="Loss (mean squared error)", type="log")
    _layout(fig, f"Loss during training (learning rate {demo.learning_rate:g})", height=360)
    fig.update_layout(showlegend=False)
    return fig


def gradient_descent_fit_chart(demo: GradientDescentDemo) -> go.Figure:
    grid = np.linspace(demo.x.min(), demo.x.max(), 50)
    fig = go.Figure(go.Scatter(x=demo.x, y=demo.y, mode="markers", name="Data",
                               marker=dict(size=7, color=OTHER_COLOR)))
    picks = sorted({0, len(demo.weights) // 4, len(demo.weights) // 2, len(demo.weights) - 1})
    for i, step in enumerate(picks):
        w, b = demo.weights[step]
        fig.add_trace(go.Scatter(x=grid, y=w * grid + b, mode="lines", name=f"After step {step}",
                                 line=dict(color=CATEGORICAL[i % len(CATEGORICAL)], width=2)))
    fig.update_xaxes(title_text="x")
    fig.update_yaxes(title_text="y", range=[demo.y.min() - 2, demo.y.max() + 2])
    return _layout(fig, "The line moving towards the data", height=360)


def scaling_chart(demo: ScalingDemo) -> go.Figure:
    fig = go.Figure(go.Bar(
        x=["Without scaling", "With standardisation"], y=[demo.accuracy_raw, demo.accuracy_scaled],
        marker=dict(color=[OTHER_COLOR, PRIMARY]), text=[f"{demo.accuracy_raw:.1%}", f"{demo.accuracy_scaled:.1%}"],
        textposition="outside", hovertemplate="%{x}<br>Test accuracy: %{y:.3f}<extra></extra>",
    ))
    fig.update_yaxes(title_text="Test accuracy", range=[0, 1.1])
    _layout(fig, "KNN test accuracy", height=340)
    fig.update_layout(bargap=0.5)
    return fig


def scaling_data_chart(demo: ScalingDemo) -> go.Figure:
    fig = go.Figure()
    for i, cls in enumerate(sorted(demo.data["target"].unique())):
        part = demo.data[demo.data["target"] == cls]
        fig.add_trace(go.Scatter(x=part["feature_1"], y=part["feature_2"], mode="markers", name=f"class {cls}",
                                 marker=dict(size=7, color=CATEGORICAL[i], symbol=SYMBOLS[i])))
    fig.update_xaxes(title_text="feature_1 (original units)")
    fig.update_yaxes(title_text=f"feature_2 (× {demo.stretch:g})")
    return _layout(fig, "The data the model sees without scaling", height=340)


def cross_validation_chart(demo: CrossValidationDemo) -> go.Figure:
    labels = [f"Fold {i + 1}" for i in range(demo.folds)]
    mean = demo.fold_scores.mean()
    fig = go.Figure(go.Bar(x=labels, y=demo.fold_scores, marker=dict(color=PRIMARY),
                           text=[f"{s:.2f}" for s in demo.fold_scores], textposition="outside",
                           hovertemplate="%{x}<br>Accuracy: %{y:.3f}<extra></extra>", name="Fold accuracy"))
    fig.add_hline(y=mean, line=dict(color="#191919", width=1.5, dash="dash"),
                  annotation_text=f"mean {mean:.3f}", annotation_position="top right")
    fig.update_yaxes(title_text="Validation accuracy", range=[0, 1.1])
    _layout(fig, f"{demo.folds}-fold cross-validation", height=360)
    fig.update_layout(showlegend=False, bargap=0.35)
    return fig


def regularization_chart(demo: RegularizationDemo, alpha: float) -> go.Figure:
    fig = go.Figure()
    for i, name in enumerate(demo.feature_names):
        relevant = demo.true_coefficients[i] != 0
        fig.add_trace(go.Scatter(
            x=demo.alphas, y=demo.coefficients[:, i], mode="lines",
            name=f"{name}{'' if relevant else ' (irrelevant)'}",
            line=dict(color=CATEGORICAL[i % len(CATEGORICAL)], width=2.5 if relevant else 1.2,
                      dash="solid" if relevant else "dot"),
            hovertemplate=f"{name}<br>alpha %{{x:.3g}}<br>weight %{{y:.3f}}<extra></extra>",
        ))
    fig.add_vline(x=alpha, line=dict(color="#191919", width=1.5, dash="dot"),
                  annotation_text="your alpha", annotation_position="top")
    fig.add_hline(y=0, line=dict(color="#9c9c9c", width=1))
    fig.update_xaxes(title_text="Penalty strength alpha (log scale)", type="log")
    fig.update_yaxes(title_text="Learned weight")
    return _layout(fig, "Ridge regression: weights shrink as the penalty grows", height=420)
