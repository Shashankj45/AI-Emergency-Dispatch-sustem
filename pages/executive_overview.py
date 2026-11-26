"""Page 1: Executive Overview — KPIs, fleet status, demand trends, and geographic hotspots."""

from __future__ import annotations

import plotly.express as px
import streamlit as st

from src.simulation.scenario_engine import ScenarioConfig, ScenarioSimulator
from src.ui.shared import get_cached_datasets, get_road_network, render_simulation_banner

st.title("🏠 Home Dashboard — Bengaluru Emergency Mobility AI")

# --- About this app ---
st.markdown("""
<div class="page-intro-box" style="background:#eff6ff;color:#0f172a;border-left:5px solid #3b82f6;padding:1rem 1.2rem;border-radius:8px;margin-bottom:1rem;">
<h4 style="margin:0 0 0.4rem 0;color:#0f172a;">What is this app?</h4>
<p style="margin:0 0 0.5rem 0;color:#0f172a;">
This is an <strong>AI-powered emergency response simulation platform</strong> built for Bengaluru, India.
It uses machine learning, road network data, and smart optimization algorithms to explore how ambulances
can reach patients faster — from dispatch to hospital handoff.
</p>
<h4 style="margin:0.6rem 0 0.4rem 0;color:#0f172a;">Why was it built?</h4>
<p style="margin:0 0 0.5rem 0;color:#0f172a;">
Every minute matters in an emergency. This system was built as a <strong>research prototype</strong>
to demonstrate how AI and data science can help reduce ambulance response times, predict where
emergencies are likely to happen, and recommend the right hospital — all in one place.
</p>
<h4 style="margin:0.6rem 0 0.4rem 0;color:#0f172a;">What does it offer?</h4>
<p style="margin:0;color:#0f172a;">
🚑 <strong>Dispatch</strong> the best ambulance &nbsp;|&nbsp;
🗺️ <strong>Optimize</strong> the fastest route &nbsp;|&nbsp;
🏥 <strong>Recommend</strong> the right hospital &nbsp;|&nbsp;
📈 <strong>Predict</strong> emergency hotspots &nbsp;|&nbsp;
🎮 <strong>Simulate</strong> emergency scenarios
</p>
</div>
""", unsafe_allow_html=True)

render_simulation_banner("All fleet counts, demand logs, and hospital capacities shown below are simulated.")

ds = get_cached_datasets()
ambulances = ds["ambulances"]
incidents = ds["emergency_incidents"]
hospitals = ds["hospitals"]
demand = ds["historical_demand"]

avail_count = int((ambulances["status"] == "available").sum())
active_inc = int((incidents["status"] == "active").sum())
sim_er_beds = int(hospitals["simulated_available_er_beds"].sum())

# Run quick reproducible baseline-vs-optimized reference snapshot on active incidents
net = get_road_network()
sim = ScenarioSimulator(net, ambulances, hospitals, incidents)
snapshot = sim.run(
    ScenarioConfig(
        name="Reference Peak Snapshot",
        num_incidents=min(12, len(incidents)),
        hour=18,
        weather_condition="Clear",
        traffic_multiplier=1.05,
        fleet_availability_pct=100.0,
        random_seed=42,
    )
)

st.markdown("### 📊 System Snapshot at a Glance")
col1, col2, col3, col4, col5 = st.columns(5)
col1.metric("🚑 Ambulances Ready", f"{avail_count} / {len(ambulances)}", f"{avail_count / len(ambulances):.0%} available")
col2.metric("🆘 Active Incidents", f"{active_inc}", f"{len(incidents)} total on record")
col3.metric(
    "⏱️ Avg AI Response Time",
    f"{snapshot.optimized_avg_response_min:.1f} min",
    f"{snapshot.avg_time_saved_min:.1f} min faster than standard",
)
col4.metric("✅ Reached in 12 min", f"{snapshot.optimized_sla_12min_pct:.0f}%", f"Standard: {snapshot.baseline_sla_12min_pct:.0f}%")
col5.metric("🏥 ER Beds Available", f"{sim_er_beds}", f"Across {len(hospitals)} hospitals")

st.divider()
st.markdown("### 📊 Charts & Trends")
c1, c2 = st.columns(2)

with c1:
    st.subheader("🕐 When Do Emergencies Happen? (By Hour & Zone)")
    hourly_zone = demand.groupby(["hour", "zone"], as_index=False)["incident_count"].mean()
    fig_demand = px.line(
        hourly_zone,
        x="hour",
        y="incident_count",
        color="zone",
        markers=True,
        labels={"hour": "Hour of Day", "incident_count": "Mean Incidents / Hour", "zone": "Bengaluru Zone"},
    )
    fig_demand.update_layout(height=360, margin=dict(l=10, r=10, t=25, b=10))
    st.plotly_chart(fig_demand, use_container_width=True)

with c2:
    st.subheader("🚑 How Many Ambulances Are Ready in Each Area?")
    fleet_summary = ambulances.groupby(["zone", "status"], as_index=False)["ambulance_id"].count()
    fleet_summary = fleet_summary.rename(columns={"ambulance_id": "count"})
    fig_fleet = px.bar(
        fleet_summary,
        x="zone",
        y="count",
        color="status",
        barmode="stack",
        color_discrete_map={"available": "#16a34a", "on_mission": "#f97316", "maintenance": "#64748b"},
        labels={"zone": "Bengaluru Zone", "count": "Ambulances", "status": "Status"},
    )
    fig_fleet.update_layout(height=360, margin=dict(l=10, r=10, t=25, b=10))
    st.plotly_chart(fig_fleet, use_container_width=True)

c3, c4 = st.columns(2)
with c3:
    st.subheader("🔥 Where Are Emergencies Clustering? (Hotspots)")
    zone_counts = (
        incidents.groupby(["zone", "emergency_type"], as_index=False)["incident_id"]
        .count()
        .rename(columns={"incident_id": "incidents"})
    )
    fig_hot = px.bar(
        zone_counts,
        x="zone",
        y="incidents",
        color="emergency_type",
        labels={"zone": "Zone", "incidents": "Incident Count", "emergency_type": "Type"},
    )
    fig_hot.update_layout(height=360, margin=dict(l=10, r=10, t=25, b=10))
    st.plotly_chart(fig_hot, use_container_width=True)

with c4:
    st.subheader("⏱️ Standard vs AI-Optimized Response Times")
    comp_melt = snapshot.per_incident_df[["incident_id", "baseline_response_min", "optimized_response_min"]].melt(
        id_vars="incident_id",
        var_name="Strategy",
        value_name="Response Time (min)",
    )
    comp_melt["Strategy"] = comp_melt["Strategy"].map(
        {"baseline_response_min": "Baseline (Nearest Geo)", "optimized_response_min": "Optimized (Traffic-Aware A*)"}
    )
    fig_box = px.box(
        comp_melt,
        x="Strategy",
        y="Response Time (min)",
        color="Strategy",
        points="all",
    )
    fig_box.update_layout(height=360, showlegend=False, margin=dict(l=10, r=10, t=25, b=10))
    st.plotly_chart(fig_box, use_container_width=True)
