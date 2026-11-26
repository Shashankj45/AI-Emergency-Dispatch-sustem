"""Page 9: Data & System Information — Transparency, data quality report, architecture."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from configs.settings import get_settings
from database.schema import fetch_dispatch_logs
from src.ui.shared import get_cached_datasets, load_quality_report, render_simulation_banner

st.title("ℹ️ App Info & Data Transparency")

st.markdown("""
<div class="page-intro-box" style="background:#f8fafc;color:#0f172a;border-left:5px solid #64748b;padding:0.9rem 1.2rem;border-radius:8px;margin-bottom:0.8rem;">
<strong>What is this page?</strong><br>
Background information about this prototype — where the simulated data comes from, how data quality is checked,
and a log of any dispatches you saved during your session.
</div>
""", unsafe_allow_html=True)

render_simulation_banner()

settings = get_settings()
ds = get_cached_datasets()
report = load_quality_report()

st.subheader("1. 📖 What You Should Know (Disclaimers)")
st.markdown(
    """
- **Public Role Identification (Demo Only)**: Choosing **Dispatcher** or **Driver** on the landing page uses simple session state for demonstration purposes only — it is **not** secure access control, and no accounts, passwords, or personal data are used.
- **Research Prototype Only**: Built to demonstrate AI-assisted ambulance dispatch and routing in Bengaluru; **not** clinically validated or connected to live 108/112 dispatch systems.
- **Road Network**: Curated Bengaluru road graph covering Central, East, North, South, and West Bengaluru (`141` junctions, `294` road segments).
- **Traffic & Weather**: Synthetic hourly simulation reflecting Bengaluru rush-hour corridors and rain conditions (`synthetic_traffic_simulation`).
- **Hospital Capacity**: Approximate public Bengaluru hospital coordinates paired with **explicitly simulated** ER/ICU bed availability (`simulated_hospital_capacity`).
- **100% Free & Local**: Uses no paid APIs, no Google Maps API, and no cloud fees — everything runs locally.
"""
)

st.subheader("2. 📦 Datasets Loaded")
summary_rows = [
    {"Dataset": name.replace("_", " ").title(), "Records": len(df), "Fields": len(df.columns)}
    for name, df in ds.items()
]
st.dataframe(pd.DataFrame(summary_rows), use_container_width=True, hide_index=True)

st.subheader("3. 📝 Recent Dispatched Missions & Audit Log")
logs = fetch_dispatch_logs(limit=20)
if logs:
    st.dataframe(pd.DataFrame(logs), use_container_width=True, hide_index=True)
else:
    st.info("No dispatches saved yet. Create a mission on the **Intelligent Ambulance Dispatch** page to record simulations here.")

with st.expander("⚙️ Advanced: Data Quality Report & System Configuration"):
    st.markdown("**ETL Data Quality & Referential Integrity Report**")
    if report:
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
