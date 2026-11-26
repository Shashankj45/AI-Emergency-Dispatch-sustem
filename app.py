"""Streamlit entrypoint for the Bengaluru AI-Powered Emergency Mobility Prototype.

Uses public role identification ('Dispatcher' or 'Driver') for demonstration
purposes only — NOT secure access control. No authentication, login,
registration, or personal information is required.
"""

from __future__ import annotations

import streamlit as st

from src.ui.shared import apply_custom_theme

st.set_page_config(
    page_title="Bengaluru Emergency Mobility AI",
    page_icon="🚑",
    layout="wide",
    initial_sidebar_state="expanded",
)

apply_custom_theme()


def _select_role(role_name: str | None) -> None:
    st.session_state["active_role"] = role_name


def _render_landing_page() -> None:
    """Public 2-option Role Identification Landing Page (no login, no credentials)."""
    st.markdown(
        """
        <div style="max-width:820px;margin:1.5rem auto 1rem auto;text-align:center;">
            <h1>🚑 Bengaluru AI Emergency Mobility &amp; Dispatch System</h1>
            <p style="font-size:1.05rem;opacity:0.9;">
                Open-source research &amp; simulation prototype for intelligent ambulance dispatch,
                traffic-aware route optimization, demand forecasting, and hospital matching across Bengaluru.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.info(
        "**Public Role Identification Notice:** Choose **Dispatcher** or **Driver** below to enter the dashboard immediately. "
        "No login, registration, password, or personal information is needed. "
        "Role selection is for **demonstration purposes only** and is **not** secure access control."
    )

    spacer_l, col_disp, col_drv, spacer_r = st.columns([0.5, 2, 2, 0.5])

    with col_disp:
        st.markdown(
            """
            <div class="page-intro-box" style="background:#eff6ff;color:#0f172a;border-left:5px solid #2563eb;padding:1.1rem 1.2rem;border-radius:10px;min-height:175px;">
                <h4 style="margin:0 0 0.5rem 0;color:#0f172a;">🖥️ Dispatcher Workspace</h4>
                <p style="margin:0;color:#0f172a;">
                    Report and assess emergencies, allocate the best available ambulance, monitor active dispatches,
                    confirm hospitals, explore ML demand/traffic forecasts, and run scenario simulations.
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
            <div class="page-intro-box" style="background:#f0fdf4;color:#0f172a;border-left:5px solid #16a34a;padding:1.1rem 1.2rem;border-radius:10px;min-height:175px;">
                <h4 style="margin:0 0 0.5rem 0;color:#0f172a;">🚑 Driver Assistance Workspace</h4>
                <p style="margin:0;color:#0f172a;">
                    View assigned emergencies, enter starting locations manually (landmark, coordinates, or map click — no GPS),
                    compare up to 3 valid traffic-aware routes, view hospitals, and update journey status.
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
        "⚠️ Research & simulation prototype only. All traffic, fleet, incident, and hospital bed data are simulated "
        "and not connected to live 108/112 emergency operations."
    )


active_role = st.session_state.get("active_role")

if active_role not in {"Dispatcher", "Driver"}:
    nav = st.navigation(
        [st.Page(_render_landing_page, title="Role Selection", icon="🚑", default=True)],
        position="hidden",
    )
    nav.run()
else:
    if active_role == "Driver":
        pages = [
            st.Page("pages/driver_assistance.py", title="Ambulance Driver Assistance", icon="🚑", default=True),
            st.Page("pages/emergency_map.py", title="Bengaluru Emergency Map", icon="🗺️"),
            st.Page("pages/hospital_recommendation.py", title="Hospital Recommendation", icon="🏥"),
            st.Page("pages/system_information.py", title="Data & System Information", icon="ℹ️"),
        ]
    else:
        pages = [
            st.Page("pages/executive_overview.py", title="Executive Overview", icon="🏠", default=True),
            st.Page("pages/emergency_map.py", title="Bengaluru Emergency Map", icon="🗺️"),
            st.Page("pages/intelligent_dispatch.py", title="Intelligent Ambulance Dispatch", icon="🚑"),
            st.Page("pages/driver_assistance.py", title="Ambulance Driver Assistance", icon="🚐"),
            st.Page("pages/traffic_prediction.py", title="Traffic Prediction", icon="🚦"),
            st.Page("pages/demand_forecasting.py", title="Emergency Demand Forecasting", icon="📈"),
            st.Page("pages/hospital_recommendation.py", title="Hospital Recommendation", icon="🏥"),
            st.Page("pages/scenario_simulation.py", title="Scenario Simulation", icon="🎮"),
            st.Page("pages/model_explainability.py", title="Model Performance & Explainability", icon="🧠"),
            st.Page("pages/system_information.py", title="Data & System Information", icon="ℹ️"),
        ]

    with st.sidebar:
        st.markdown("## 🚑 Bengaluru Emergency AI")
        st.success(f"**Role:** {active_role} *(Demo Mode)*")
        st.button(
            "🔄 Switch Role / Landing Page",
            use_container_width=True,
            key="btn_switch_role",
            on_click=_select_role,
            args=(None,),
        )
        st.caption("Public role identification is for demonstration only — not secure access control.")
        st.divider()
        st.caption("⚠️ All data is **synthetic & simulated**. Not a real emergency system.")

    nav = st.navigation(pages)
    nav.run()
