"""Page 10: Data Transparency, Quality & System Architecture."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from configs.settings import get_settings
from database.schema import fetch_dispatch_logs, fetch_missions
from src.ui.shared import get_cached_datasets, load_quality_report, render_simulation_banner

st.title("Data Transparency, Quality & System Information")
st.caption("Dataset provenance, ETL integrity verification, audit logs, and redacted runtime configuration.")
render_simulation_banner()

settings = get_settings()
ds = get_cached_datasets()
report = load_quality_report()

st.subheader("1. Data Source Transparency & Scope")
st.markdown(
    """
- **Public Role Identification (Demo Only)**: Choosing `Dispatcher` or `Driver` on the landing page uses Streamlit `session_state` for workflow separation only; it is **not** secure access control, and no credentials or personal data are collected.
- **Research Prototype Scope**: Built for Bengaluru emergency mobility simulation and analysis; **not** clinically validated or connected to live 108/112 dispatch infrastructure.
- **Road Network**: Curated Bengaluru arterial and neighborhood junction graph (`141` nodes, `294` edges across Central, East, North, South, and West Bengaluru) with an optional local-safe `OSMnx` hook.
- **Traffic & Weather**: Synthetic hourly simulation reflecting Bengaluru rush-hour corridors and rain conditions (`synthetic_traffic_simulation`).
- **Hospital Capacity**: Approximate public Bengaluru hospital coordinates paired with **explicitly simulated** ER/ICU bed counts (`simulated_hospital_capacity`).
- **Zero Paid APIs**: Runs 100% locally with open-source libraries and SQLite/SQLAlchemy (`OLLAMA_ENABLED=false` by default).
"""
)

st.subheader("2. Loaded Datasets")
summary_rows = [
    {"Dataset": name, "Rows": len(df), "Columns": len(df.columns)}
    for name, df in ds.items()
]
st.dataframe(pd.DataFrame(summary_rows), use_container_width=True, hide_index=True)

st.subheader("3. Recent Dispatched Missions & Audit Log (SQLite)")
missions = fetch_missions(active_only=False, limit=15)
if missions:
    st.markdown("**Mission Workflow Records**")
    st.dataframe(
        pd.DataFrame(missions)[
            [
                "mission_id",
                "incident_id",
                "emergency_category",
                "priority",
                "dest_label",
                "assigned_ambulance_id",
                "confirmed_hospital_id",
                "journey_status",
            ]
        ],
        use_container_width=True,
        hide_index=True,
    )

logs = fetch_dispatch_logs(limit=20)
if logs:
    st.markdown("**Dispatch Audit Log**")
    st.dataframe(pd.DataFrame(logs), use_container_width=True, hide_index=True)
elif not missions:
    st.info("No mission or dispatch logs recorded yet. Create a mission in Intelligent Ambulance Dispatch.")

with st.expander("ETL Data Quality Report & Redacted Configuration"):
    if report:
        st.markdown("**ETL Data Quality & Referential Integrity**")
        st.dataframe(pd.DataFrame(report.get("tables", [])), use_container_width=True, hide_index=True)
        st.json(report.get("referential_integrity", {}))
    else:
        st.info("Data quality report not generated yet.")

    st.markdown("**Runtime Configuration (Redacted)**")
    st.json(
        {
            "app_env": settings.app_env,
            "random_seed": settings.random_seed,
            "use_osmnx_live": settings.use_osmnx_live,
            "ollama_enabled": settings.ollama_enabled,
            "zones": settings.zones,
            "dispatch_weights": settings.dispatch_weights.model_dump(),
            "hospital_weights": settings.hospital_weights.model_dump(),
        }
    )
