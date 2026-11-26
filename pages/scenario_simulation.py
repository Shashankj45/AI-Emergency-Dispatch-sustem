"""Page 8: Scenario Simulation Engine — Stress-test traffic, closures, fleet, and demand."""

from __future__ import annotations

import plotly.express as px
import streamlit as st

from src.evaluation.ollama_explainer import generate_grounded_explanation
from src.simulation.scenario_engine import ScenarioConfig, ScenarioSimulator
from src.ui.shared import get_cached_datasets, get_road_network, render_simulation_banner
from src.utils.validators import VALID_WEATHER_CONDITIONS

st.title("Scenario Simulation & Before/After Evaluation")
st.caption(
    "Stress-test dispatch policies under peak congestion, weather degradation, road closures, and fleet constraints."
)
render_simulation_banner(
    "All scenario metrics are SIMULATION RESULTS comparing Baseline (nearest geo + shortest-distance) "
    "against Optimized (priority-weighted global matching + A* traffic-aware routing)."
)

ds = get_cached_datasets()
network = get_road_network()
sim = ScenarioSimulator(network, ds["ambulances"], ds["hospitals"], ds["emergency_incidents"])

with st.form("scenario_form"):
    st.subheader("Scenario Parameters")
    c1, c2, c3 = st.columns(3)
    scenario_name = c1.text_input("Scenario Name", value="Monsoon Peak + Silk Board Disruption")
    num_incidents = c1.slider("Simultaneous Incidents", 5, 45, 18)
    hour = c1.slider("Time of Day (Hour)", 0, 23, 18)

    weather = c2.selectbox("Weather Condition", sorted(VALID_WEATHER_CONDITIONS), index=2)
    traffic_mult = c2.slider("Traffic Congestion Multiplier", 0.75, 1.75, 1.20, 0.05)
    fleet_pct = c2.slider("Available Fleet (%)", 25, 100, 80, 5)

    fleet_dist = c3.selectbox(
        "Fleet Positioning Strategy",
        ["current", "demand_balanced", "centralized"],
        format_func=lambda x: {
            "current": "Current Bengaluru Stations",
            "demand_balanced": "Demand-Balanced Redistribution",
            "centralized": "Centralized Hub Concentration",
        }[x],
    )
    hosp_cap = c3.slider("Hospital Capacity Factor", 0.30, 1.50, 0.85, 0.05)

    major_edges = ds["road_edges"][ds["road_edges"]["road_type"].isin(["expressway", "arterial"])].copy()
    edge_options = {
        f"{r.road_name} ({r.edge_id})": r.edge_id
        for r in major_edges.itertuples(index=False)
    }
    closed_labels = st.multiselect("Simulated Road Closures", list(edge_options.keys()), default=[])
    seed = st.number_input("Reproducible Random Seed", min_value=1, max_value=99999, value=42)
    submitted = st.form_submit_button("Run Simulation", type="primary")

cfg = ScenarioConfig(
    name=scenario_name.strip() or "Custom Scenario",
    num_incidents=num_incidents,
    hour=hour,
    weather_condition=weather,
    traffic_multiplier=traffic_mult,
    fleet_availability_pct=float(fleet_pct),
    fleet_distribution=fleet_dist,
    closed_edge_ids=[edge_options[lbl] for lbl in closed_labels],
    hospital_capacity_factor=hosp_cap,
    random_seed=int(seed),
)

if submitted or "last_sim_summary" not in st.session_state:
    st.session_state["last_sim_summary"] = sim.run(cfg)

summary = st.session_state["last_sim_summary"]

st.warning(summary.disclaimer)

m1, m2, m3, m4, m5, m6 = st.columns(6)
m1.metric("Baseline Avg ETA", f"{summary.baseline_avg_response_min:.1f} min", f"P90: {summary.baseline_p90_response_min:.1f} min")
m2.metric("Optimized Avg ETA", f"{summary.optimized_avg_response_min:.1f} min", f"P90: {summary.optimized_p90_response_min:.1f} min")
m3.metric("Avg Time Saved", f"{summary.avg_time_saved_min:.1f} min", f"{summary.pct_time_reduction:.1f}% change")
m4.metric("12-Min SLA (Opt vs. Base)", f"{summary.optimized_sla_12min_pct:.0f}%", f"Baseline: {summary.baseline_sla_12min_pct:.0f}%")
m5.metric("Fleet Utilization", f"{summary.ambulance_utilization_pct:.1f}%", f"{summary.available_ambulances} ready")
m6.metric("Unserved Incidents", f"{summary.optimized_unserved}", f"Baseline: {summary.baseline_unserved}")

expl = generate_grounded_explanation(
    "simulation",
    {
        "scenario_name": summary.scenario_name,
        "num_incidents": summary.num_incidents,
        "optimized_avg_response_min": summary.optimized_avg_response_min,
        "baseline_avg_response_min": summary.baseline_avg_response_min,
        "avg_time_saved_min": summary.avg_time_saved_min,
        "pct_time_reduction": summary.pct_time_reduction,
    },
)
st.info(f"**Simulation Interpretation ({expl['source']}):** {expl['explanation']}")

c_left, c_right = st.columns(2)
per_df = summary.per_incident_df

with c_left:
    st.subheader("Response Time Distribution: Baseline vs. Optimized")
    melted = per_df[["incident_id", "baseline_response_min", "optimized_response_min"]].melt(
        id_vars="incident_id", var_name="Strategy", value_name="Response Time (min)"
    )
    melted["Strategy"] = melted["Strategy"].map(
        {"baseline_response_min": "Baseline", "optimized_response_min": "Optimized"}
    )
    fig_hist = px.histogram(
        melted.dropna(),
        x="Response Time (min)",
        color="Strategy",
        barmode="overlay",
        nbins=15,
        opacity=0.72,
    )
    st.plotly_chart(fig_hist, use_container_width=True)

with c_right:
    st.subheader("Per-Incident Response Comparison by Priority")
    fig_scatter = px.scatter(
        per_df.dropna(subset=["baseline_response_min", "optimized_response_min"]),
        x="baseline_response_min",
        y="optimized_response_min",
        color="priority",
        hover_data=["incident_id", "zone", "emergency_type", "time_saved_min"],
        labels={
            "baseline_response_min": "Baseline ETA (min)",
            "optimized_response_min": "Optimized ETA (min)",
            "priority": "Priority",
        },
    )
    max_val = max(
        per_df["baseline_response_min"].max(skipna=True) or 10,
        per_df["optimized_response_min"].max(skipna=True) or 10,
    )
    fig_scatter.add_shape(type="line", x0=0, y0=0, x1=max_val, y1=max_val, line=dict(dash="dash", color="gray"))
    st.plotly_chart(fig_scatter, use_container_width=True)

st.subheader("Detailed Simulated Dispatch Outcomes")
st.dataframe(per_df, use_container_width=True, hide_index=True)
