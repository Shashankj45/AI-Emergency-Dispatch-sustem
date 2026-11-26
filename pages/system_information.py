"""Page 9: Data & System Information — Transparency, data quality report, architecture."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from configs.settings import get_settings
from database.schema import fetch_dispatch_logs
from src.ui.shared import get_cached_datasets, load_quality_report, render_simulation_banner

st.title("Data Transparency, Quality & System Architecture")
render_simulation_banner()

settings = get_settings()
ds = get_cached_datasets()
report = load_quality_report()

st.subheader("1. Data Source Transparency & Ethical Disclaimers")
st.markdown(
    """
- **Prototype Scope**: Research & engineering simulation platform for Bengaluru emergency mobility; **not** clinically validated or connected to live 108/112 dispatch systems.
- **Road Network**: Curated Bengaluru arterial & neighborhood junction graph (141 nodes, 294 edges across Central, East, North, South, and West Bengaluru) with optional local-safe OSMnx support.
- **Traffic & Weather**: Synthetic hourly simulation modeled on Bengaluru diurnal rush-hour corridors and monsoon patterns (`synthetic_traffic_simulation`).
- **Hospital Capacity**: Approximate public Bengaluru hospital coordinates paired with **explicitly simulated** ER/ICU bed availability (`simulated_hospital_capacity`).
- **No External Paid APIs**: Runs 100% locally with open-source Python libraries and SQLite/SQLAlchemy. Optional Ollama support is disabled by default.
"""
)

st.subheader("2. Dataset Overview")
summary_rows = [
    {"Dataset": name, "Rows": len(df), "Columns": len(df.columns)}
    for name, df in ds.items()
]
st.dataframe(pd.DataFrame(summary_rows), use_container_width=True, hide_index=True)

st.subheader("3. ETL Data Quality & Referential Integrity Report")
if report:
    st.dataframe(pd.DataFrame(report.get("tables", [])), use_container_width=True, hide_index=True)
    st.json(report.get("referential_integrity", {}))
else:
    st.info("Data quality report not generated yet.")

st.subheader("4. Recent Simulated Dispatch Audit Log (SQLite)")
logs = fetch_dispatch_logs(limit=20)
if logs:
    st.dataframe(pd.DataFrame(logs), use_container_width=True, hide_index=True)
else:
    st.caption("No dispatch logs recorded yet. Enable 'Record dispatch simulation to SQLite log' on the Intelligent Dispatch page.")

st.subheader("5. Runtime Configuration (Redacted)")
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
