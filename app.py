"""Streamlit entrypoint for the Bengaluru Emergency Mobility & Dispatch Platform.

Uses session-backed public role identification ('Dispatcher' or 'Driver') for
demonstration purposes only — not secure access control.
"""

from __future__ import annotations

import streamlit as st

from src.ui.shared import apply_custom_theme

st.set_page_config(
    page_title="Bengaluru Emergency Mobility & Dispatch",
    page_icon=":material/emergency:",
    layout="wide",
    initial_sidebar_state="expanded",
)

apply_custom_theme()


def _select_role(role_name: str | None) -> None:
    st.session_state["active_role"] = role_name


def _render_landing_page() -> None:
    """Public two-role entry view (no authentication or credential storage)."""
    st.markdown(
        """
        <div style="max-width:840px;margin:1.75rem auto 1.25rem auto;">
            <h1 style="margin-bottom:0.35rem;">Bengaluru Emergency Mobility & Dispatch Platform</h1>
            <p style="font-size:1.0rem;opacity:0.85;margin-top:0;">
                Research and simulation prototype for traffic-aware ambulance routing, multi-criteria unit allocation,
                demand forecasting, and clinical-capability hospital matching.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.info(
        "Select a workspace role below to continue. No registration, credentials, or personal information are required. "
        "Role selection is a demonstration workflow switch only and does not enforce access control."
    )

    _, col_disp, col_drv, _ = st.columns([0.4, 2, 2, 0.4])

    with col_disp:
        st.markdown(
            """
            <div class="role-card">
                <h4 style="margin:0 0 0.5rem 0;">Dispatcher Console</h4>
                <p style="margin:0;opacity:0.9;font-size:0.93rem;">
                    Log and categorize incoming incidents, run multi-criteria ambulance allocation,
                    monitor active missions, review hospital suitability, and execute stress simulations.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.button(
            "Continue as Dispatcher",
            type="primary",
            use_container_width=True,
            key="btn_role_dispatcher",
            on_click=_select_role,
            args=("Dispatcher",),
        )

    with col_drv:
        st.markdown(
            """
            <div class="role-card driver">
                <h4 style="margin:0 0 0.5rem 0;">Driver Assistance Terminal</h4>
                <p style="margin:0;opacity:0.9;font-size:0.93rem;">
                    Inspect assigned missions, specify origin and destination manually (landmark search,
                    coordinates, or map click), compare up to three valid routes, and update journey status.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.button(
            "Continue as Driver",
            type="primary",
            use_container_width=True,
            key="btn_role_driver",
            on_click=_select_role,
            args=("Driver",),
        )

    st.divider()
    st.caption(
        "Research & simulation prototype. Traffic, emergency incident, fleet, and hospital capacity data "
        "are synthetic and not connected to live 108/112 dispatch infrastructure."
    )


active_role = st.session_state.get("active_role")

if active_role not in {"Dispatcher", "Driver"}:
    nav = st.navigation(
        [st.Page(_render_landing_page, title="Role Selection", icon=":material/emergency:", default=True)],
        position="hidden",
    )
    nav.run()
else:
    if active_role == "Driver":
        pages = [
            st.Page("pages/driver_assistance.py", title="Ambulance Driver Assistance", icon=":material/local_shipping:", default=True),
            st.Page("pages/emergency_map.py", title="Bengaluru Emergency Map", icon=":material/map:"),
            st.Page("pages/hospital_recommendation.py", title="Hospital Recommendation", icon=":material/local_hospital:"),
            st.Page("pages/system_information.py", title="Data & System Information", icon=":material/info:"),
        ]
    else:
        pages = [
            st.Page("pages/executive_overview.py", title="Executive Overview", icon=":material/dashboard:", default=True),
            st.Page("pages/emergency_map.py", title="Bengaluru Emergency Map", icon=":material/map:"),
            st.Page("pages/intelligent_dispatch.py", title="Intelligent Ambulance Dispatch", icon=":material/medical_services:"),
            st.Page("pages/driver_assistance.py", title="Ambulance Driver Assistance", icon=":material/local_shipping:"),
            st.Page("pages/traffic_prediction.py", title="Traffic Prediction", icon=":material/traffic:"),
            st.Page("pages/demand_forecasting.py", title="Emergency Demand Forecasting", icon=":material/trending_up:"),
            st.Page("pages/hospital_recommendation.py", title="Hospital Recommendation", icon=":material/local_hospital:"),
            st.Page("pages/scenario_simulation.py", title="Scenario Simulation", icon=":material/tune:"),
            st.Page("pages/model_explainability.py", title="Model Performance & Explainability", icon=":material/query_stats:"),
            st.Page("pages/system_information.py", title="Data & System Information", icon=":material/info:"),
        ]

    with st.sidebar:
        st.markdown("### Bengaluru EMS Mobility")
        st.caption(f"Active Workspace: **{active_role}** (Demo Session)")
        st.button(
            "Switch Role / Landing Page",
            use_container_width=True,
            key="btn_switch_role",
            on_click=_select_role,
            args=(None,),
        )
        st.caption("Public role selection is for demonstration workflow only, not access control.")
        st.divider()
        st.caption("All telemetry and bed counts are synthetic simulation data.")

    nav = st.navigation(pages)
    nav.run()
