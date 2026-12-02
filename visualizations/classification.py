"""Charts for evaluating a trained classifier on the test set."""

from __future__ import annotations

from typing import Any

import numpy as np
import plotly.graph_objects as go
from sklearn.metrics import auc, precision_recall_curve, roc_curve

from visualizations.dataset import CATEGORICAL, PRIMARY, TEXT, TEXT_SECONDARY, _layout

REFERENCE_LINE = dict(color="#9c9c9c", width=1.5, dash="dash")
SEQUENTIAL_BLUE = [[0.0, "#f4f8fe"], [0.5, "#6aabf1"], [1.0, "#0f4a96"]]


def confusion_matrix_chart(cm: np.ndarray, labels: list[Any]) -> go.Figure:
    """Counts with row percentages. Rows = actual class, columns = predicted class."""
    names = [str(label) for label in labels]
    row_totals = cm.sum(axis=1, keepdims=True)
    share = np.divide(cm, row_totals, out=np.zeros_like(cm, dtype=float), where=row_totals > 0)
    fig = go.Figure(go.Heatmap(
        z=cm, x=names, y=names, colorscale=SEQUENTIAL_BLUE, showscale=False, xgap=2, ygap=2,
        customdata=share,
        hovertemplate="Actual: %{y}<br>Predicted: %{x}<br>Rows: %{z}<br>Share of actual: %{customdata:.1%}"
                      "<extra></extra>",
    ))
    peak = cm.max() if cm.size else 0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            dark_cell = peak and cm[i, j] > 0.55 * peak
            fig.add_annotation(
                x=names[j], y=names[i], showarrow=False,
                text=f"<b>{cm[i, j]}</b><br><span style='font-size:11px'>{share[i, j]:.0%}</span>",
                font=dict(color="#ffffff" if dark_cell else TEXT, size=14),
            )
    fig.update_xaxes(title_text="Predicted class", type="category", side="bottom")
    fig.update_yaxes(title_text="Actual class", type="category", autorange="reversed", showgrid=False)
    size = max(340, min(640, 120 + 70 * len(names)))
    return _layout(fig, "Confusion matrix (test set)", height=size)


def _binary_scores(scores: np.ndarray) -> np.ndarray:
    return scores if scores.ndim == 1 else scores[:, 1]


def roc_chart(y_true, scores: np.ndarray, labels: list[Any]) -> go.Figure:
    """ROC curve (binary) or one-vs-rest ROC curves per class (multiclass)."""
    y_true = np.asarray(y_true)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", line=REFERENCE_LINE,
                             name="Random guessing", hoverinfo="skip"))
    if len(labels) == 2:
        curves = [(labels[1], y_true == labels[1], _binary_scores(scores))]
    else:
        curves = [(label, y_true == label, scores[:, i]) for i, label in enumerate(labels)]
    for i, (label, positives, s) in enumerate(curves[: len(CATEGORICAL)]):
        if positives.all() or not positives.any():
            continue
        fpr, tpr, _ = roc_curve(positives, s)
        name = f"{label} (AUC {auc(fpr, tpr):.3f})" if len(labels) > 2 else f"Model (AUC {auc(fpr, tpr):.3f})"
        fig.add_trace(go.Scatter(
            x=fpr, y=tpr, mode="lines", name=name, line=dict(color=CATEGORICAL[i], width=2),
            hovertemplate="False positive rate: %{x:.2f}<br>True positive rate: %{y:.2f}<extra></extra>",
        ))
    fig.update_xaxes(title_text="False positive rate (false alarms)", range=[0, 1])
    fig.update_yaxes(title_text="True positive rate (recall)", range=[0, 1.02])
    title = "ROC curve" if len(labels) == 2 else "ROC curves, one class vs the rest"
    return _layout(fig, title, height=420)


def precision_recall_chart(y_true, scores: np.ndarray, labels: list[Any]) -> go.Figure:
    y_true = np.asarray(y_true)
    fig = go.Figure()
    if len(labels) == 2:
        curves = [(labels[1], y_true == labels[1], _binary_scores(scores))]
    else:
        curves = [(label, y_true == label, scores[:, i]) for i, label in enumerate(labels)]
    for i, (label, positives, s) in enumerate(curves[: len(CATEGORICAL)]):
        if not positives.any():
            continue
        precision, recall, _ = precision_recall_curve(positives, s)
        base_rate = positives.mean()
        name = f"{label}" if len(labels) > 2 else "Model"
        fig.add_trace(go.Scatter(
            x=recall, y=precision, mode="lines", name=name, line=dict(color=CATEGORICAL[i], width=2),
            hovertemplate="Recall: %{x:.2f}<br>Precision: %{y:.2f}<extra></extra>",
        ))
        if len(labels) == 2:
            fig.add_trace(go.Scatter(x=[0, 1], y=[base_rate, base_rate], mode="lines", line=REFERENCE_LINE,
                                     name=f"Random guessing ({base_rate:.0%} positive)", hoverinfo="skip"))
    fig.update_xaxes(title_text="Recall (share of real positives found)", range=[0, 1])
    fig.update_yaxes(title_text="Precision (share of alarms that were right)", range=[0, 1.02])
    title = (f"Precision-recall curve (positive class: {labels[1]})" if len(labels) == 2
             else "Precision-recall curves, one class vs the rest")
    return _layout(fig, title, height=420)


def actual_vs_predicted_counts(y_true, y_pred, labels: list[Any]) -> go.Figure:
    """How many test rows each class has, versus how many the model predicted."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    names = [str(label) for label in labels]
    actual = [int((y_true == label).sum()) for label in labels]
    predicted = [int((y_pred == label).sum()) for label in labels]
    fig = go.Figure([
        go.Bar(x=names, y=actual, name="Actual", marker=dict(color=CATEGORICAL[0]),
               hovertemplate="Class %{x}<br>Actual rows: %{y}<extra></extra>"),
        go.Bar(x=names, y=predicted, name="Predicted", marker=dict(color=CATEGORICAL[1]),
               hovertemplate="Class %{x}<br>Predicted rows: %{y}<extra></extra>"),
    ])
    fig.update_xaxes(title_text="Class", type="category")
    fig.update_yaxes(title_text="Test rows")
    _layout(fig, "Actual vs predicted class counts (test set)", height=360)
    fig.update_layout(barmode="group", bargap=0.3, bargroupgap=0.08)
    return fig


def _lighten(hex_color: str, amount: float = 0.75) -> str:
    """Mix a colour with white, for background regions behind the data points."""
    hex_color = hex_color.lstrip("#")
    r, g, b = (int(hex_color[i:i + 2], 16) for i in (0, 2, 4))
    mix = lambda c: int(c + (255 - c) * amount)  # noqa: E731
    return f"#{mix(r):02x}{mix(g):02x}{mix(b):02x}"


def decision_boundary_chart(pipeline, x_feature: str, y_feature: str, X_test, y_test, labels: list[Any],
                            title: str, resolution: int = 200) -> go.Figure:
    """Predicted class for every point of a grid, with the test rows on top.

    ``pipeline`` must use exactly the two plotted features (see core.model_trainer.boundary_model).
    Correctly classified test rows keep their class marker; misclassified ones are drawn as crosses.
    """
    import pandas as pd
    from visualizations.dataset import SYMBOLS

    x = X_test[x_feature].to_numpy(dtype=float)
    y = X_test[y_feature].to_numpy(dtype=float)
    x_pad, y_pad = (x.max() - x.min()) * 0.08 or 1.0, (y.max() - y.min()) * 0.08 or 1.0
    xs = np.linspace(x.min() - x_pad, x.max() + x_pad, resolution)
    ys = np.linspace(y.min() - y_pad, y.max() + y_pad, resolution)
    grid_x, grid_y = np.meshgrid(xs, ys)
    grid = pd.DataFrame({x_feature: grid_x.ravel(), y_feature: grid_y.ravel()})
    predicted = pipeline.predict(grid)
    index_of = {label: i for i, label in enumerate(labels)}
    z = np.vectorize(index_of.get)(predicted).reshape(grid_x.shape).astype(float)

    n = len(labels)
    colorscale = []
    for i in range(n):
        color = _lighten(CATEGORICAL[i % len(CATEGORICAL)])
        colorscale += [[i / n, color], [(i + 1) / n, color]]
    fig = go.Figure(go.Heatmap(
        x=xs, y=ys, z=z, zmin=-0.5, zmax=n - 0.5, colorscale=colorscale, showscale=False,
        hoverinfo="skip", zsmooth=False,
    ))

    y_true = np.asarray(y_test)
    y_pred = pipeline.predict(X_test[[x_feature, y_feature]])
    for i, label in enumerate(labels[: len(CATEGORICAL)]):
        mask = y_true == label
        if not mask.any():
            continue
        color = CATEGORICAL[i]
        correct = mask & (y_pred == y_true)
        wrong = mask & (y_pred != y_true)
        fig.add_trace(go.Scatter(
            x=x[correct], y=y[correct], mode="markers", name=f"{label}",
            marker=dict(size=8, color=color, symbol=SYMBOLS[i], line=dict(width=1, color="#ffffff")),
            hovertemplate=f"Actual: {label}<br>{x_feature}: %{{x:.3g}}<br>{y_feature}: %{{y:.3g}}<extra></extra>",
        ))
        if wrong.any():
            fig.add_trace(go.Scatter(
                x=x[wrong], y=y[wrong], mode="markers", name=f"{label} (misclassified)",
                marker=dict(size=11, color=color, symbol="x", line=dict(width=1.5, color="#191919")),
                hovertemplate=f"Actual: {label} (misclassified)<br>{x_feature}: %{{x:.3g}}<br>"
                              f"{y_feature}: %{{y:.3g}}<extra></extra>",
            ))
    fig.update_xaxes(title_text=x_feature, range=[xs[0], xs[-1]], showgrid=False)
    fig.update_yaxes(title_text=y_feature, range=[ys[0], ys[-1]], showgrid=False)
    _layout(fig, title, height=500)
    fig.update_layout(legend=dict(title=dict(text="Test rows (actual class)")))
    return fig
