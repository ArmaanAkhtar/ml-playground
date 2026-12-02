"""Charts for evaluating a trained regression model on the test set."""

from __future__ import annotations

import numpy as np
import plotly.graph_objects as go

from visualizations.dataset import PRIMARY, _layout

REFERENCE_LINE = dict(color="#9c9c9c", width=1.5, dash="dash")
MARKER = dict(size=8, color=PRIMARY, opacity=0.8, line=dict(width=1, color="#ffffff"))


def actual_vs_predicted(y_true, y_pred) -> go.Figure:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    low = float(min(y_true.min(), y_pred.min()))
    high = float(max(y_true.max(), y_pred.max()))
    pad = (high - low) * 0.05 or 1.0
    fig = go.Figure([
        go.Scatter(x=[low - pad, high + pad], y=[low - pad, high + pad], mode="lines", line=REFERENCE_LINE,
                   name="Perfect prediction", hoverinfo="skip"),
        go.Scatter(x=y_true, y=y_pred, mode="markers", marker=MARKER, name="Test rows",
                   hovertemplate="Actual: %{x:.3g}<br>Predicted: %{y:.3g}<extra></extra>"),
    ])
    fig.update_xaxes(title_text="Actual value", range=[low - pad, high + pad])
    fig.update_yaxes(title_text="Predicted value", range=[low - pad, high + pad])
    return _layout(fig, "Actual vs predicted (test set)", height=440)


def residual_plot(y_true, y_pred) -> go.Figure:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    residuals = y_true - y_pred
    fig = go.Figure([
        go.Scatter(x=[y_pred.min(), y_pred.max()], y=[0, 0], mode="lines", line=REFERENCE_LINE,
                   name="Zero error", hoverinfo="skip"),
        go.Scatter(x=y_pred, y=residuals, mode="markers", marker=MARKER, name="Test rows",
                   hovertemplate="Predicted: %{x:.3g}<br>Error (actual - predicted): %{y:.3g}<extra></extra>"),
    ])
    fig.update_xaxes(title_text="Predicted value")
    fig.update_yaxes(title_text="Residual (actual - predicted)")
    return _layout(fig, "Residuals vs predicted values", height=400)


def residual_distribution(y_true, y_pred, bins: int = 30) -> go.Figure:
    residuals = np.asarray(y_true, dtype=float) - np.asarray(y_pred, dtype=float)
    fig = go.Figure(go.Histogram(
        x=residuals, nbinsx=bins, marker=dict(color=PRIMARY, line=dict(color="#ffffff", width=2)),
        hovertemplate="Residual: %{x}<br>Rows: %{y}<extra></extra>", name="Residuals",
    ))
    fig.add_vline(x=0, line=REFERENCE_LINE)
    fig.update_xaxes(title_text="Residual (actual - predicted)")
    fig.update_yaxes(title_text="Number of test rows")
    _layout(fig, "Distribution of residuals", height=360)
    fig.update_layout(showlegend=False)
    return fig


def fit_chart(X_test, y_test, curve, feature: str, is_exact: bool) -> go.Figure:
    """Test rows against one feature, with the model's prediction curve."""
    fig = go.Figure([
        go.Scatter(x=X_test[feature], y=y_test, mode="markers", marker=MARKER, name="Test rows (actual)",
                   hovertemplate=f"{feature}: %{{x:.3g}}<br>Actual: %{{y:.3g}}<extra></extra>"),
        go.Scatter(x=curve[feature], y=curve["prediction"], mode="lines", name="Model prediction",
                   line=dict(color="#f47230", width=2.5),
                   hovertemplate=f"{feature}: %{{x:.3g}}<br>Predicted: %{{y:.3g}}<extra></extra>"),
    ])
    fig.update_xaxes(title_text=feature)
    fig.update_yaxes(title_text="Target")
    title = "Regression fit" if is_exact else f"Model prediction as {feature} changes (other features held fixed)"
    return _layout(fig, title, height=440)
