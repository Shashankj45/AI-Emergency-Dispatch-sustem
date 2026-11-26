"""Page 2: Live-Style Emergency Map — Road network, congestion, ambulances, hospitals, and routes."""

from __future__ import annotations

import streamlit as st
from streamlit_folium import st_folium

from src.route_optimization.map_visualizer import build_bengaluru_map
from src.route_optimization.routing_engine import RouteOptimizer
from src.ui.shared import (
    get_cached_datasets,
    get_road_network,
    get_traffic_predictor,
    render_simulation_banner,
)
from src.utils.validators import VALID_WEATHER_CONDITIONS

st.title("🗺️ Emergency Map — Bengaluru")

st.markdown("""
<div class="page-intro-box" style="background:#f0fdf4;color:#0f172a;border-left:5px solid #16a34a;padding:0.9rem 1.2rem;border-radius:8px;margin-bottom:0.8rem;">
<strong>What is this page?</strong><br>
This map shows you where ambulances 🚑, hospitals 🏥, and active incidents 🆘 are located across Bengaluru.
You can also compare routes — the AI picks the fastest path considering predicted traffic, not just the shortest distance.
<br><br>
<strong>How to use it:</strong> Pick a time of day and weather condition on the left, then select two junctions
to compare routes. The map updates automatically.
</div>
""", unsafe_allow_html=True)

render_simulation_banner("Traffic overlay uses ML predictions on simulated road conditions (not live GPS/sensor feeds).")

ds = get_cached_datasets()
network = get_road_network()
predictor = get_traffic_predictor()

with st.sidebar:
    st.subheader("🕐 Adjust Traffic Conditions")
    st.caption("Change the time and weather to see how traffic affects routes.")
    hour = st.slider("Hour of Day", 0, 23, 18)
    day_name = st.selectbox("Day of Week", ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"], index=2)
    dow = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"].index(day_name)
    weather = st.selectbox("Weather Condition", sorted(VALID_WEATHER_CONDITIONS), index=0)
    show_active_only = st.checkbox("Show only active incidents", value=True)
    show_congestion = st.checkbox("Show road congestion layer", value=True)

precip = {"Clear": 0.0, "Cloudy": 0.0, "Mist/Fog": 0.0, "Light Rain": 4.0, "Heavy Rain": 15.0}[weather]
vis = {"Clear": 10.5, "Cloudy": 8.5, "Mist/Fog": 2.8, "Light Rain": 5.5, "Heavy Rain": 2.5}[weather]

edge_preds = predictor.predict_edges(
    ds["road_edges"], hour=hour, day_of_week=dow, weather_condition=weather, precipitation_mm=precip, visibility_km=vis
)
pred_map = dict(zip(edge_preds["edge_id"], edge_preds["predicted_congestion"]))
network.apply_traffic_conditions(hour=hour, weather_condition=weather, edge_congestion_predictions=pred_map)

incidents_df = ds["emergency_incidents"]
if show_active_only:
    incidents_df = incidents_df[incidents_df["status"] == "active"].copy()

st.subheader("🔀 Route Comparison — Which path gets there fastest?")
st.caption("Select a start and end point from major Bengaluru junctions to compare three route strategies.")
c1, c2 = st.columns(2)
nodes_df = ds["road_nodes"]
major_nodes = nodes_df[nodes_df["is_major_junction"]].sort_values("name")
node_labels = {f"{r.name} ({r.zone})": r for r in major_nodes.itertuples(index=False)}

with c1:
    orig_label = st.selectbox("Origin Junction", list(node_labels.keys()), index=0)
with c2:
    dest_label = st.selectbox("Destination Junction", list(node_labels.keys()), index=min(15, len(node_labels) - 1))

orig = node_labels[orig_label]
dest = node_labels[dest_label]
router = RouteOptimizer(network)
route_comp = router.compare_routes(float(orig.lat), float(orig.lon), float(dest.lat), float(dest.lon))

m1, m2, m3, m4 = st.columns(4)
short_r = route_comp["shortest_distance"]
fast_r = route_comp["fastest_static"]
traf_r = route_comp["traffic_aware_astar"]
m1.metric("📏 Shortest Route", f"{short_r.total_distance_km:.2f} km", f"{short_r.estimated_time_min:.1f} min")
m2.metric("⚡ Fastest (No Traffic)", f"{fast_r.total_distance_km:.2f} km", f"{fast_r.estimated_time_min:.1f} min")
m3.metric("🤖 AI Traffic-Aware Route", f"{traf_r.total_distance_km:.2f} km", f"{traf_r.estimated_time_min:.1f} min")
m4.metric("⏱️ Time Saved by AI", f"{route_comp['estimated_time_saved_min']:.1f} min", f"Avg congestion {traf_r.avg_congestion:.0%}")

fmap = build_bengaluru_map(
    network=network,
    hospitals_df=ds["hospitals"],
    ambulances_df=ds["ambulances"],
    incidents_df=incidents_df,
    routes={
        "shortest_distance": short_r,
        "fastest_static": fast_r,
        "traffic_aware_astar": traf_r,
    },
    show_road_congestion=show_congestion,
)
st_folium(fmap, width=None, height=560, returned_objects=[])
