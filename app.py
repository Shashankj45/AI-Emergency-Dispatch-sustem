"""Streamlit entrypoint for the Bengaluru AI-Powered Emergency Mobility Prototype."""

from __future__ import annotations

import streamlit as st

from configs.settings import get_settings
from src.ui.shared import apply_custom_theme

st.set_page_config(
    page_title="Bengaluru Emergency Mobility AI",
    page_icon="🚑",
    layout="wide",
    initial_sidebar_state="expanded",
)

apply_custom_theme()
settings = get_settings()

pages = [
    st.Page("pages/executive_overview.py", title="Executive Overview", icon="📊", default=True),
    st.Page("pages/emergency_map.py", title="Live-Style Emergency Map", icon="🗺️"),
    st.Page("pages/intelligent_dispatch.py", title="Intelligent Dispatch", icon="🚑"),
    st.Page("pages/traffic_prediction.py", title="Traffic Prediction", icon="🚦"),
    st.Page("pages/demand_forecasting.py", title="Demand Forecasting", icon="📈"),
    st.Page("pages/hospital_recommendation.py", title="Hospital Recommendation", icon="🏥"),
    st.Page("pages/scenario_simulation.py", title="Scenario Simulation", icon="🧪"),
    st.Page("pages/model_explainability.py", title="Model Performance & SHAP", icon="🧠"),
    st.Page("pages/system_information.py", title="Data & System Info", icon="ℹ️"),
]

with st.sidebar:
    st.markdown("### Bengaluru EMS Mobility AI")
    st.caption("Research & Simulation Prototype (Synthetic Data)")
    st.divider()

nav = st.navigation(pages)
nav.run()
