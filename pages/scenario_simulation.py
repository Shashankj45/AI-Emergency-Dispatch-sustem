"""Page 7: Scenario Simulation Engine — Stress-test traffic, closures, fleet, and demand."""

from __future__ import annotations

import plotly.express as px
import streamlit as st

from src.evaluation.ollama_explainer import generate_grounded_explanation
from src.simulation.scenario_engine import ScenarioConfig, ScenarioSimulator
from src.ui.shared import get_cached_datasets, get_road_network, render_simulation_banner
from src.utils.validators import VALID_WEATHER_CONDITIONS

st.title("🎮 Run a Simulation")

st.markdown("""
<div class="page-intro-box" style="background:#fff1f2;color:#0f172a;border-left:5px solid #e11d48;padding:0.9rem 1.2rem;border-radius:8px;margin-bottom:0.8rem;">
<strong>What is this page?</strong><br>
Test different emergency scenarios and see how the AI-optimized system performs compared to a standard
"send the nearest ambulance" approach. You can simulate heavy traffic, rain, road closures, fewer ambulances, and more.
<br><br>
<strong>How to use it:</strong>
<ol style="margin:0.4rem 0 0 1rem;padding:0;">
<li>Adjust the conditions using the form below</li>
<li>Click <strong>Run Simulation</strong></li>
<li>Compare the <strong>Standard Approach</strong> vs the <strong>AI-Optimized Approach</strong></li>
</ol>
</div>
""", unsafe_allow_html=True)

render_simulation_banner(
    "All scenario metrics are SIMULATION RESULTS comparing Baseline (nearest geo + shortest-distance) "
    "against Optimized (priority-weighted global matching + A* traffic-aware routing)."
)

ds = get_cached_datasets()
network = get_road_network()
sim = ScenarioSimulator(net := network, ds["ambulances"], ds["hospitals"], ds["emergency_incidents"])

with st.form("scenario_form"):
    st.subheader("⚙️ Set Up Your Scenario")
    st.caption("Adjust the emergency conditions below, then click **Run Simulation** to see the results.")
    c1, c2, c3 = st.columns(3)
    scenario_name = c1.text_input("Scenario Name", value="Monsoon Peak + Silk Board Disruption",
                                   help="Give your scenario a memorable name")
    num_incidents = c1.slider("Number of Emergencies", 5, 45, 18,
                               help="How many incidents happen simultaneously?")
    hour = c1.slider("Time of Day (Hour)", 0, 23, 18,
                      help="6–9 AM and 5–9 PM are peak congestion hours")

    weather = c2.selectbox("🌦️ Weather", sorted(VALID_WEATHER_CONDITIONS), index=2)
    traffic_mult = c2.slider("Traffic Congestion Level", 0.75, 1.75, 1.20, 0.05,
                              help="1.0 = normal. 1.5 = very heavy. 1.75 = severe gridlock")
    fleet_pct = c2.slider("% of Ambulances Available", 25, 100, 80, 5,
                           help="Simulate a reduced fleet — e.g. some vehicles in maintenance")

    fleet_dist = c3.selectbox(
        "🚑 Ambulance Station Strategy",
        ["current", "demand_balanced", "centralized"],
        format_func=lambda x: {
            "current": "Current Bengaluru Stations",
            "demand_balanced": "Spread by Demand (Smarter)",
            "centralized": "Centralized Hub",
        }[x],
        help="Where are ambulances stationed? 'Spread by Demand' puts more units in busier zones."
    )
    hosp_cap = c3.slider("Hospital Capacity Factor", 0.30, 1.50, 0.85, 0.05,
                          help="0.5 = hospitals half-full. 1.5 = extra capacity available")

    major_edges = ds["road_edges"][ds["road_edges"]["road_type"].isin(["expressway", "arterial"])].copy()
    edge_options = {
        f"{r.road_name} ({r.edge_id})": r.edge_id
        for r in major_edges.itertuples(index=False)
    }
    closed_labels = st.multiselect("🚧 Simulate Road Closures (Optional)", list(edge_options.keys()), default=[],
                                    help="Block specific roads — the AI will find alternate routes")
    seed = st.number_input("Reproducibility Seed", min_value=1, max_value=99999, value=42,
                            help="Same seed = same random incidents each run, so you can compare fairly")
    submitted = st.form_submit_button("🚀 Run Simulation", type="primary")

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
m1.metric("🔴 Standard Avg Arrival", f"{summary.baseline_avg_response_min:.1f} min", f"P90: {summary.baseline_p90_response_min:.1f} min")
m2.metric("🟢 AI Optimized Arrival", f"{summary.optimized_avg_response_min:.1f} min", f"P90: {summary.optimized_p90_response_min:.1f} min")
m3.metric("⏱️ Time Saved", f"{summary.avg_time_saved_min:.1f} min", f"{summary.pct_time_reduction:.1f}% faster")
m4.metric("✅ Reached in 12 min", f"{summary.optimized_sla_12min_pct:.0f}%", f"Standard: {summary.baseline_sla_12min_pct:.0f}%")
m5.metric("🚑 Fleet Used", f"{summary.ambulance_utilization_pct:.1f}%", f"{summary.available_ambulances} units available")
m6.metric("❌ Unserved Incidents", f"{summary.optimized_unserved}", f"Standard: {summary.baseline_unserved}")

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
    st.subheader("📊 Response Times: Standard vs AI (Before & After)")
    st.caption("Green bars = AI-optimized. Red bars = standard nearest-ambulance approach.")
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
    st.subheader("🔵 Each Incident: Standard vs AI Response Time")
    st.caption("Points below the dashed line = AI was faster. Points above = standard was faster.")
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

st.subheader("📋 Detailed Results for Every Incident")
st.caption("Shows the assigned ambulance, hospital, response time, and time saved for each simulated emergency.")
st.dataframe(per_df, use_container_width=True, hide_index=True)
