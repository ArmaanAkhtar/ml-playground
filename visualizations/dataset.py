"""Dataset exploration charts (Plotly).

Colour rules used across the app:
* Classes use a fixed, colour-blind-checked categorical order and are never
  cycled. With more than 8 classes, the rarest are grouped into "Other".
* Classes also get distinct marker symbols, so identity never depends on colour.
* Correlation uses a diverging blue-grey-red scale centred on zero.
"""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go

# Validated categorical palette (light surface), fixed order.
CATEGORICAL = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
OTHER_COLOR = "#9c9c9c"
SYMBOLS = ["circle", "square", "diamond", "triangle-up", "cross", "x", "triangle-down", "pentagon"]
PRIMARY = "#257de0"
DIVERGING = [[0.0, "#2370cd"], [0.25, "#9dc8f7"], [0.5, "#efefef"], [0.75, "#f5a5a5"], [1.0, "#dc3c3d"]]

TEXT = "#191919"
TEXT_SECONDARY = "#666666"
GRID = "#ececec"

MAX_SCATTER_POINTS = 5000
MAX_HEATMAP_COLUMNS = 30


def _layout(fig: go.Figure, title: str, height: int = 420) -> go.Figure:
    fig.update_layout(
        title=dict(text=title, font=dict(size=15, color=TEXT), x=0, xanchor="left"),
        height=height,
        margin=dict(l=10, r=10, t=50, b=10),
        paper_bgcolor="#ffffff",
        plot_bgcolor="#ffffff",
        font=dict(family="Source Sans Pro, sans-serif", color=TEXT_SECONDARY, size=12),
        legend=dict(title_font=dict(color=TEXT), font=dict(color=TEXT)),
        hoverlabel=dict(bgcolor="#ffffff", font_color=TEXT, bordercolor="#d0d5dd"),
    )
    fig.update_xaxes(showgrid=False, linecolor="#d0d5dd", zeroline=False, title_font=dict(color=TEXT_SECONDARY))
    fig.update_yaxes(gridcolor=GRID, linecolor="#d0d5dd", zeroline=False, title_font=dict(color=TEXT_SECONDARY))
    return fig


def limit_classes(labels: pd.Series, max_classes: int = len(CATEGORICAL)) -> pd.Series:
    """Keep the most frequent classes; group the rest as 'Other' (never invent extra colours)."""
    labels = labels.astype("string").fillna("(missing)")
    counts = labels.value_counts()
    if len(counts) <= max_classes:
        return labels
    keep = set(counts.index[: max_classes - 1])
    return labels.where(labels.isin(keep), "Other")


def _class_order(labels: pd.Series) -> list[str]:
    """Stable order: sorted class names (numerically when possible), 'Other' last."""
    unique = [u for u in labels.unique() if u != "Other"]
    try:
        unique.sort(key=lambda v: float(v))
    except (TypeError, ValueError):
        unique.sort()
    return unique + (["Other"] if "Other" in set(labels) else [])


def scatter_plot(data: pd.DataFrame, x: str, y: str, color_by: str | None = None,
                 color_is_categorical: bool = True) -> tuple[go.Figure, bool]:
    """Scatter of two columns. Returns (figure, was_sampled)."""
    sampled = len(data) > MAX_SCATTER_POINTS
    frame = data.sample(MAX_SCATTER_POINTS, random_state=0) if sampled else data
    fig = go.Figure()

    if color_by and color_is_categorical:
        labels = limit_classes(frame[color_by])
        for i, cls in enumerate(_class_order(labels)):
            part = frame[labels == cls]
            color = OTHER_COLOR if cls == "Other" else CATEGORICAL[i % len(CATEGORICAL)]
            fig.add_trace(go.Scatter(
                x=part[x], y=part[y], mode="markers", name=f"{color_by} = {cls}",
                marker=dict(size=8, color=color, symbol=SYMBOLS[i % len(SYMBOLS)], opacity=0.85,
                            line=dict(width=1, color="#ffffff")),
                hovertemplate=f"{x}: %{{x:.3g}}<br>{y}: %{{y:.3g}}<br>{color_by}: {cls}<extra></extra>",
            ))
    elif color_by:
        fig.add_trace(go.Scatter(
            x=frame[x], y=frame[y], mode="markers", name=color_by,
            marker=dict(size=8, color=frame[color_by], colorscale=[[0, "#cce3fd"], [1, "#0e3d7e"]],
                        showscale=True, colorbar=dict(title=dict(text=color_by)), opacity=0.9,
                        line=dict(width=1, color="#ffffff")),
            hovertemplate=f"{x}: %{{x:.3g}}<br>{y}: %{{y:.3g}}<br>{color_by}: %{{marker.color:.3g}}<extra></extra>",
        ))
    else:
        fig.add_trace(go.Scatter(
            x=frame[x], y=frame[y], mode="markers", name="rows",
            marker=dict(size=8, color=PRIMARY, opacity=0.8, line=dict(width=1, color="#ffffff")),
            hovertemplate=f"{x}: %{{x:.3g}}<br>{y}: %{{y:.3g}}<extra></extra>",
        ))

    fig.update_xaxes(title_text=x)
    fig.update_yaxes(title_text=y)
    title = f"{y} vs {x}" + (f" ({MAX_SCATTER_POINTS:,} random rows shown)" if sampled else "")
    _layout(fig, title, height=460)
    fig.update_layout(showlegend=bool(color_by and color_is_categorical))
    return fig, sampled


def histogram(data: pd.DataFrame, column: str, bins: int = 30) -> go.Figure:
    series = data[column].dropna()
    fig = go.Figure(go.Histogram(
        x=series, nbinsx=bins, marker=dict(color=PRIMARY, line=dict(color="#ffffff", width=2)),
        hovertemplate=f"{column}: %{{x}}<br>rows: %{{y}}<extra></extra>",
    ))
    fig.update_xaxes(title_text=column)
    fig.update_yaxes(title_text="Number of rows")
    return _layout(fig, f"Distribution of {column}", height=360)


def category_bars(data: pd.DataFrame, column: str, title: str | None = None) -> go.Figure:
    """Bar chart of value counts; used for categorical features and class targets."""
    labels = limit_classes(data[column], max_classes=20)
    counts = labels.value_counts()
    order = _class_order(pd.Series(counts.index))
    counts = counts.reindex(order)
    share = counts / counts.sum()
    fig = go.Figure(go.Bar(
        x=[str(v) for v in counts.index], y=counts.values, marker=dict(color=PRIMARY),
        text=[f"{p:.0%}" for p in share.values], textposition="outside", textfont=dict(color=TEXT_SECONDARY),
        customdata=share.values,
        hovertemplate=f"{column}: %{{x}}<br>rows: %{{y}}<br>share: %{{customdata:.1%}}<extra></extra>",
    ))
    fig.update_xaxes(title_text=column, type="category")
    fig.update_yaxes(title_text="Number of rows")
    _layout(fig, title or f"Counts of {column}", height=360)
    fig.update_traces(marker_line_width=0)
    fig.update_layout(bargap=0.35, yaxis_range=[0, counts.max() * 1.15])
    return fig


def correlation_heatmap(data: pd.DataFrame) -> tuple[go.Figure | None, str | None]:
    """Pearson correlation of numeric columns. Returns (figure, note)."""
    numeric = data.select_dtypes("number")
    numeric = numeric.loc[:, numeric.nunique() > 1]
    if numeric.shape[1] < 2:
        return None, "At least two numeric, non-constant columns are needed for a correlation heatmap."
    note = None
    if numeric.shape[1] > MAX_HEATMAP_COLUMNS:
        numeric = numeric.iloc[:, :MAX_HEATMAP_COLUMNS]
        note = f"Showing the first {MAX_HEATMAP_COLUMNS} numeric columns."
    corr = numeric.corr()
    show_text = corr.shape[0] <= 12
    fig = go.Figure(go.Heatmap(
        z=corr.values, x=corr.columns, y=corr.index, zmin=-1, zmax=1, colorscale=DIVERGING,
        colorbar=dict(title=dict(text="r"), tickvals=[-1, -0.5, 0, 0.5, 1]),
        text=corr.round(2).values if show_text else None,
        texttemplate="%{text}" if show_text else None,
        textfont=dict(size=11, color=TEXT),
        xgap=2, ygap=2,
        hovertemplate="%{y} vs %{x}<br>r = %{z:.2f}<extra></extra>",
    ))
    size = max(360, min(720, 60 + 40 * corr.shape[0]))
    _layout(fig, "Correlation between numeric columns (Pearson r)", height=size)
    fig.update_yaxes(autorange="reversed", showgrid=False)
    return fig, note


def feature_distributions(data: pd.DataFrame, columns: list[str], group_by: str | None = None) -> go.Figure:
    """Box plots of several numeric features, optionally split by class, on standardised scales.

    Values are shown as z-scores so features with very different units fit on one axis.
    """
    fig = go.Figure()
    frame = data[columns + ([group_by] if group_by else [])].dropna(subset=columns, how="all")
    z = (frame[columns] - frame[columns].mean()) / frame[columns].std(ddof=0).replace(0, 1)
    long = z.melt(var_name="feature", value_name="z")
    if group_by:
        labels = limit_classes(frame[group_by])
        long["group"] = pd.concat([labels] * len(columns), ignore_index=True).values
        for i, cls in enumerate(_class_order(labels)):
            part = long[long["group"] == cls]
            color = OTHER_COLOR if cls == "Other" else CATEGORICAL[i % len(CATEGORICAL)]
            fig.add_trace(go.Box(x=part["feature"], y=part["z"], name=f"{group_by} = {cls}",
                                 marker=dict(color=color, size=4), line=dict(width=1.5), boxpoints=False))
        fig.update_layout(boxmode="group")
    else:
        fig.add_trace(go.Box(x=long["feature"], y=long["z"], marker=dict(color=PRIMARY, size=4),
                             line=dict(width=1.5), boxpoints="outliers", name="all rows"))
    fig.update_yaxes(title_text="Standardised value (z-score)")
    _layout(fig, "Feature distributions (standardised)", height=420)
    fig.update_layout(showlegend=bool(group_by))
    return fig


def target_distribution(data: pd.DataFrame, target: str, is_categorical: bool) -> go.Figure:
    if is_categorical:
        return category_bars(data, target, title=f"Target classes: {target}")
    fig = histogram(data, target)
    fig.update_layout(title_text=f"Target distribution: {target}")
    return fig
