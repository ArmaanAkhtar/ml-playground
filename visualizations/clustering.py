"""Charts for clustering results."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_samples

from visualizations.dataset import CATEGORICAL, OTHER_COLOR, SYMBOLS, TEXT_SECONDARY, _layout

NOISE_COLOR = "#9c9c9c"
MAX_SILHOUETTE_POINTS = 3000


def cluster_name(label: int) -> str:
    return "Noise" if label == -1 else f"Cluster {label + 1}"


def _color(i: int) -> str:
    return CATEGORICAL[i] if i < len(CATEGORICAL) else OTHER_COLOR


def pca_projection(X_model: np.ndarray, random_state: int = 42) -> tuple[np.ndarray, list[float]]:
    """2D principal-component projection of the preprocessed features, with variance explained."""
    pca = PCA(n_components=2, random_state=random_state)
    coords = pca.fit_transform(X_model)
    return coords, [float(v) for v in pca.explained_variance_ratio_]


def cluster_scatter(x: np.ndarray, y: np.ndarray, labels: np.ndarray, x_title: str, y_title: str,
                    title: str, centres: dict[int, tuple[float, float]] | None = None) -> go.Figure:
    fig = go.Figure()
    cluster_ids = sorted(c for c in set(labels) if c != -1)
    for i, cluster in enumerate(cluster_ids):
        mask = labels == cluster
        fig.add_trace(go.Scatter(
            x=x[mask], y=y[mask], mode="markers", name=f"{cluster_name(cluster)} ({mask.sum()})",
            marker=dict(size=8, color=_color(i), symbol=SYMBOLS[i % len(SYMBOLS)], opacity=0.85,
                        line=dict(width=1, color="#ffffff")),
            hovertemplate=f"{cluster_name(cluster)}<br>{x_title}: %{{x:.3g}}<br>{y_title}: %{{y:.3g}}<extra></extra>",
        ))
    noise = labels == -1
    if noise.any():
        fig.add_trace(go.Scatter(
            x=x[noise], y=y[noise], mode="markers", name=f"Noise ({noise.sum()})",
            marker=dict(size=7, color=NOISE_COLOR, symbol="x-thin", line=dict(width=1.5, color=NOISE_COLOR)),
            hovertemplate=f"Noise<br>{x_title}: %{{x:.3g}}<br>{y_title}: %{{y:.3g}}<extra></extra>",
        ))
    if centres:
        fig.add_trace(go.Scatter(
            x=[c[0] for c in centres.values()], y=[c[1] for c in centres.values()], mode="markers",
            name="Cluster centres", marker=dict(size=16, color="#191919", symbol="star",
                                                line=dict(width=1.5, color="#ffffff")),
            text=[cluster_name(k) for k in centres],
            hovertemplate="Centre of %{text}<br>" + x_title + ": %{x:.3g}<br>" + y_title + ": %{y:.3g}<extra></extra>",
        ))
    fig.update_xaxes(title_text=x_title)
    fig.update_yaxes(title_text=y_title)
    return _layout(fig, title, height=500)


def centres_in(X: pd.DataFrame, x_feature: str, y_feature: str, labels: np.ndarray) -> dict[int, tuple[float, float]]:
    """Mean position of each cluster's members on two original features."""
    centres = {}
    for cluster in sorted(c for c in set(labels) if c != -1):
        members = X.loc[labels == cluster, [x_feature, y_feature]]
        centres[cluster] = (float(members[x_feature].mean()), float(members[y_feature].mean()))
    return centres


def cluster_sizes(labels: np.ndarray) -> go.Figure:
    ids = sorted(set(labels), key=lambda c: (c == -1, c))
    counts = [int((labels == c).sum()) for c in ids]
    colors, index = [], 0
    for c in ids:
        if c == -1:
            colors.append(NOISE_COLOR)
        else:
            colors.append(_color(index))
            index += 1
    total = sum(counts)
    fig = go.Figure(go.Bar(
        x=[cluster_name(c) for c in ids], y=counts, marker=dict(color=colors),
        text=[f"{n / total:.0%}" for n in counts], textposition="outside", textfont=dict(color=TEXT_SECONDARY),
        hovertemplate="%{x}<br>Points: %{y}<extra></extra>",
    ))
    fig.update_xaxes(title_text="Cluster", type="category")
    fig.update_yaxes(title_text="Number of points")
    _layout(fig, "Cluster sizes", height=360)
    fig.update_layout(bargap=0.35, yaxis_range=[0, max(counts) * 1.15])
    return fig


def silhouette_chart(X_model: np.ndarray, labels: np.ndarray, average: float,
                     random_state: int = 42) -> tuple[go.Figure, bool]:
    """Per-point silhouette values, sorted within each cluster. Returns (figure, was_sampled)."""
    keep = labels != -1
    X_c, labels_c = X_model[keep], labels[keep]
    sampled = len(labels_c) > MAX_SILHOUETTE_POINTS
    if sampled:
        idx = np.random.default_rng(random_state).choice(len(labels_c), MAX_SILHOUETTE_POINTS, replace=False)
        X_c, labels_c = X_c[idx], labels_c[idx]
    values = silhouette_samples(X_c, labels_c)
    fig = go.Figure()
    y_offset = 0
    for i, cluster in enumerate(sorted(set(labels_c))):
        v = np.sort(values[labels_c == cluster])
        positions = np.arange(y_offset, y_offset + len(v))
        fig.add_trace(go.Bar(
            x=v, y=positions, orientation="h", name=cluster_name(cluster),
            marker=dict(color=_color(i), line=dict(width=0)), width=1.0,
            hovertemplate=f"{cluster_name(cluster)}<br>Silhouette: %{{x:.2f}}<extra></extra>",
        ))
        y_offset += len(v) + max(10, len(labels_c) // 60)
    fig.add_vline(x=average, line=dict(color="#191919", width=1.5, dash="dash"),
                  annotation_text=f"average {average:.2f}", annotation_position="top")
    fig.add_vline(x=0, line=dict(color="#9c9c9c", width=1))
    fig.update_xaxes(title_text="Silhouette value (how well each point fits its cluster)", range=[-1, 1])
    fig.update_yaxes(title_text="Points, grouped by cluster", showticklabels=False, showgrid=False)
    _layout(fig, "Silhouette analysis", height=460)
    fig.update_layout(bargap=0)
    return fig, sampled
