"""Small shared helpers for the Streamlit layer."""

from __future__ import annotations

import html
import os
from datetime import datetime
from pathlib import Path

import streamlit as st

from core.experiment_manager import ExperimentManager

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DB_PATH = PROJECT_ROOT / "data" / "experiments.db"

SESSION_DEFAULTS = {
    "dataset": None,          # pandas DataFrame, set by Dataset Studio (Phase 2)
    "dataset_meta": None,     # dict: name, source, problem_type, target, features
    "last_trained": None,     # dict: algorithm name, metric summary (Phase 3)
}


def init_session_state() -> None:
    for key, value in SESSION_DEFAULTS.items():
        st.session_state.setdefault(key, value)


def get_db_path() -> Path:
    """Database location; override with the ML_PLAYGROUND_DB environment variable."""
    return Path(os.environ.get("ML_PLAYGROUND_DB", DEFAULT_DB_PATH))


def get_experiment_manager() -> ExperimentManager:
    return ExperimentManager(get_db_path())


def format_duration(seconds: float) -> str:
    if seconds < 1:
        return f"{seconds * 1000:.0f} ms"
    if seconds < 60:
        return f"{seconds:.2f} s"
    minutes, secs = divmod(seconds, 60)
    return f"{int(minutes)} min {secs:.0f} s"


def format_timestamp(iso_value: str | None) -> str:
    """Convert a stored UTC ISO timestamp to local time for display."""
    if not iso_value:
        return "-"
    try:
        return datetime.fromisoformat(iso_value).astimezone().strftime("%Y-%m-%d %H:%M")
    except ValueError:
        return iso_value


def apply_base_styles() -> None:
    """Light-touch CSS on top of the theme in .streamlit/config.toml."""
    st.markdown(
        """
        <style>
        .block-container { padding-top: 2.5rem; max-width: 1200px; }
        h1, h2, h3 { color: #0F1B2D; letter-spacing: -0.01em; }
        div[data-testid="stMetric"] {
            background: #FFFFFF;
            border: 1px solid #E3E8EF;
            border-radius: 8px;
            padding: 0.9rem 1rem;
        }
        div[data-testid="stMetricLabel"] p { color: #52607A; font-size: 0.85rem; }
        div[data-testid="stMetricValue"] { font-size: 1.6rem; font-weight: 600; }
        .mlp-card { background: #FFFFFF; border: 1px solid #E3E8EF; border-radius: 8px;
                    padding: 0.9rem 1rem; height: 100%; min-height: 5.75rem; }
        .mlp-card-label { color: #52607A; font-size: 0.85rem; margin-bottom: 0.35rem; }
        .mlp-card-value { color: #0F1B2D; font-size: 1.15rem; font-weight: 600; line-height: 1.3;
                          overflow-wrap: anywhere; }
        a[data-testid="stPageLink-NavLink"] p { color: #2563EB; font-weight: 600; }
        .mlp-subtitle { color: #52607A; font-size: 1.05rem; margin-top: -0.6rem; }
        .mlp-muted { color: #6B7891; font-size: 0.9rem; }
        </style>
        """,
        unsafe_allow_html=True,
    )


def coming_in_phase(module_name: str, phase: int, description: str) -> None:
    """Honest placeholder for modules not built yet. Deliberately has no buttons."""
    st.title(module_name)
    st.markdown(f'<p class="mlp-subtitle">{description}</p>', unsafe_allow_html=True)
    st.info(f"This module is scheduled for Phase {phase} of development and is not available yet.")


def render_issues(issues) -> None:
    """Show validation findings grouped by severity: errors, then warnings, then notes."""
    groups = [("error", st.error), ("warning", st.warning), ("info", st.info)]
    for severity, show in groups:
        messages = [i.message for i in issues if i.severity == severity]
        if len(messages) == 1:
            show(messages[0])
        elif messages:
            show("\n".join(f"- {m}" for m in messages))


def text_card(container, label: str, value: str) -> None:
    """A card like st.metric, but for names: the value wraps instead of being cut off."""
    container.markdown(
        f'<div class="mlp-card"><div class="mlp-card-label">{html.escape(label)}</div>'
        f'<div class="mlp-card-value">{html.escape(value)}</div></div>',
        unsafe_allow_html=True,
    )
