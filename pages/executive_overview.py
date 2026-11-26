"""Page 1: Executive Overview — KPIs, fleet status, demand trends, and geographic hotspots."""

from __future__ import annotations

import plotly.express as px
import streamlit as st

from src.simulation.scenario_engine import ScenarioConfig, ScenarioSimulator
from src.ui.shared import get_cached_datasets, get_road_network, render_simulation_banner

st.title("Executive Overview — Bengaluru Emergency Mobility")
st.caption(
    "System-wide operational snapshot across Central, East, North, South, and West Bengaluru zones "
    "combining fleet readiness, historical demand profiles, and baseline-vs-optimized response benchmarks."
)
render_simulation_banner("All fleet counts, demand logs, and hospital capacities shown below are simulated.")

ds = get_cached_datasets()
ambulances = ds["ambulances"]
incidents = ds["emergency_incidents"]
hospitals = ds["hospitals"]
demand = ds["historical_demand"]

avail_count = int((ambulances["status"] == "available").sum())
active_inc = int((incidents["status"] == "active").sum())
sim_er_beds = int(hospitals["simulated_available_er_beds"].sum())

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

col1, col2, col3, col4, col5 = st.columns(5)
col1.metric("Available Ambulances", f"{avail_count} / {len(ambulances)}", f"{avail_count / len(ambulances):.0%} ready")
col2.metric("Active Incidents (Sim)", f"{active_inc}", f"{len(incidents)} total logged")
col3.metric(
    "Avg Optimized ETA (Sim)",
    f"{snapshot.optimized_avg_response_min:.1f} min",
    f"-{snapshot.avg_time_saved_min:.1f} min vs baseline",
)
col4.metric("12-Min SLA Rate (Sim)", f"{snapshot.optimized_sla_12min_pct:.0f}%", f"Baseline: {snapshot.baseline_sla_12min_pct:.0f}%")
col5.metric("Simulated ER Beds", f"{sim_er_beds}", f"Across {len(hospitals)} hospitals")

st.divider()

c1, c2 = st.columns(2)
with c1:
    st.subheader("Hourly Emergency Demand Profile by Zone")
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
    st.subheader("Ambulance Fleet Availability by Zone")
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
    st.subheader("Incident Distribution by Zone & Category")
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
    st.subheader("Baseline vs. Optimized Response Distribution (Simulated)")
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
