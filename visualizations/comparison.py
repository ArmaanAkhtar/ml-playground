"""Charts for comparing several models."""

from __future__ import annotations

import plotly.graph_objects as go

from core.comparison import ComparisonResult
from core.evaluator import METRIC_INFO
from visualizations.dataset import CATEGORICAL, PRIMARY, TEXT_SECONDARY, _layout


def metric_comparison_chart(result: ComparisonResult, metric: str) -> go.Figure:
    """Horizontal bars, best model on top. Validation (with spread) and test side by side."""
    info = METRIC_INFO[metric]
    ranked = list(reversed(result.ranked(metric)))  # plotly draws bottom-up
    names = [s.name for s in ranked]
    fig = go.Figure()
    source = result.ranking_source()
    label = "Score on all rows" if source == "all rows" else "Test set"
    # Horizontal grouped bars are drawn bottom-up, so the test trace goes first to put validation on top.
    fig.add_trace(go.Bar(
        y=names, x=[s.test.get(metric) for s in ranked], orientation="h", name=label,
        marker=dict(color=CATEGORICAL[1] if source == "validation" else PRIMARY),
        hovertemplate=f"%{{y}}<br>{label}: %{{x:.4f}}<extra></extra>",
    ))
    if source == "validation":
        fig.add_trace(go.Bar(
            y=names, x=[s.validation_mean.get(metric) for s in ranked], orientation="h",
            name=f"Validation ({result.cv_folds}-fold mean)", marker=dict(color=CATEGORICAL[0]),
            error_x=dict(type="data", array=[s.validation_std.get(metric) or 0 for s in ranked],
                         color=TEXT_SECONDARY, thickness=1.5, width=4),
            hovertemplate="%{y}<br>Validation: %{x:.4f}<extra></extra>",
        ))
    direction = "higher is better" if info.higher_is_better else "lower is better"
    fig.update_xaxes(title_text=f"{info.label} ({direction})")
    fig.update_yaxes(showgrid=False)
    _layout(fig, f"{info.label} by algorithm (best at the top)", height=max(320, 90 + 70 * len(names)))
    fig.update_layout(barmode="group", bargap=0.3, bargroupgap=0.08,
                      showlegend=source == "validation", legend=dict(traceorder="reversed"))
    return fig


def training_time_chart(result: ComparisonResult) -> go.Figure:
    models = sorted(result.successful, key=lambda s: s.training_seconds)
    fig = go.Figure(go.Bar(
        y=[s.name for s in models], x=[s.training_seconds * 1000 for s in models], orientation="h",
        marker=dict(color=PRIMARY), hovertemplate="%{y}<br>%{x:.1f} ms<extra></extra>",
    ))
    fig.update_xaxes(title_text="Training time (milliseconds)")
    fig.update_yaxes(showgrid=False)
    _layout(fig, "Training time (one fit on the training rows)", height=max(280, 80 + 50 * len(models)))
    fig.update_layout(bargap=0.35)
    return fig
