import numpy as np
import pandas as pd

from core.data_generator import generate_dataset
from visualizations import dataset as charts


def test_scatter_one_trace_per_class():
    data = generate_dataset("blobs", n_samples=200, n_classes=4).data
    fig, sampled = charts.scatter_plot(data, "feature_1", "feature_2", color_by="target")
    assert len(fig.data) == 4 and not sampled
    # fixed colour order, never cycled
    assert [t.marker.color for t in fig.data] == charts.CATEGORICAL[:4]


def test_many_classes_fold_into_other():
    labels = pd.Series([f"c{i % 12}" for i in range(240)])
    limited = charts.limit_classes(labels)
    assert limited.nunique() == len(charts.CATEGORICAL)
    assert "Other" in set(limited)


def test_large_scatter_is_sampled_and_says_so():
    data = pd.DataFrame(np.random.default_rng(0).normal(size=(6000, 2)), columns=["a", "b"])
    fig, sampled = charts.scatter_plot(data, "a", "b")
    assert sampled and "random rows shown" in fig.layout.title.text


def test_heatmap_needs_two_numeric_columns():
    fig, note = charts.correlation_heatmap(pd.DataFrame({"a": [1, 2, 3]}))
    assert fig is None and note
    data = generate_dataset("linear_regression", n_features=3).data
    fig, _ = charts.correlation_heatmap(data)
    assert fig.data[0].z.shape == (4, 4)


def test_other_charts_build():
    data = generate_dataset("moons").data
    assert charts.histogram(data, "feature_1").data
    assert charts.target_distribution(data, "target", is_categorical=True).data
    assert charts.feature_distributions(data, ["feature_1", "feature_2"], group_by="target").data
