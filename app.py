"""ML Playground entry point.

Run with:  streamlit run app.py

This file only configures the page, shared state and navigation.
Each module lives in views/, and all ML logic lives in core/.
"""

import streamlit as st

from utils.helpers import apply_base_styles, init_session_state

st.set_page_config(
    page_title="ML Playground",
    layout="wide",
    initial_sidebar_state="expanded",
)

init_session_state()
apply_base_styles()

PAGES = [
    st.Page("views/overview.py", title="Overview", icon=":material/dashboard:", default=True),
    st.Page("views/dataset_studio.py", title="Dataset Studio", icon=":material/table_chart:"),
    st.Page("views/model_laboratory.py", title="Model Laboratory", icon=":material/science:"),
    st.Page("views/model_comparison.py", title="Model Comparison", icon=":material/compare_arrows:"),
    st.Page("views/learning_center.py", title="Learning Center", icon=":material/school:"),
    st.Page("views/experiment_history.py", title="Experiment History", icon=":material/history:"),
]

with st.sidebar:
    st.markdown("### ML Playground")
    st.caption("Explore. Train. Understand.")

navigation = st.navigation(PAGES, position="sidebar")
navigation.run()
