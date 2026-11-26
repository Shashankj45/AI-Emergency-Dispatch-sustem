"""Page 5: Traffic Congestion Prediction — ML speed/congestion forecasts and model benchmarks."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from src.ui.shared import (
    get_cached_datasets,
    get_traffic_bundle,
    get_traffic_predictor,
    render_simulation_banner,
)
from src.utils.validators import VALID_WEATHER_CONDITIONS

st.title("Traffic Congestion & Speed Prediction")
st.caption(
    "Segment-level congestion and travel-speed estimation conditioned on time of day, road hierarchy, "
    "weather conditions, and nearby incidents."
)
render_simulation_banner("Predictions are trained and evaluated on synthetic Bengaluru road traffic observations.")

ds = get_cached_datasets()
bundle = get_traffic_bundle()
predictor = get_traffic_predictor()

c1, c2, c3, c4 = st.columns(4)
hour = c1.slider("Hour of Day", 0, 23, 18)
day_name = c2.selectbox("Day of Week", ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"], index=4)
dow = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"].index(day_name)
weather = c3.selectbox("Weather Condition", sorted(VALID_WEATHER_CONDITIONS), index=0)
inc_zone_flag = c4.checkbox("Simulate Nearby Incident (Arterials)", value=False)

precip = {"Clear": 0.0, "Cloudy": 0.0, "Mist/Fog": 0.0, "Light Rain": 4.5, "Heavy Rain": 16.0}[weather]
vis = {"Clear": 10.5, "Cloudy": 8.5, "Mist/Fog": 2.8, "Light Rain": 5.5, "Heavy Rain": 2.4}[weather]
nearby_edges = (
    set(ds["road_edges"][ds["road_edges"]["road_type"] == "arterial"]["edge_id"].head(20))
    if inc_zone_flag
    else set()
)

preds_df = predictor.predict_edges(
    ds["road_edges"],
    hour=hour,
    day_of_week=dow,
    weather_condition=weather,
    precipitation_mm=precip,
    visibility_km=vis,
    nearby_incident_edges=nearby_edges,
)

k1, k2, k3, k4 = st.columns(4)
k1.metric("Selected Model", bundle["best_model_name"])
k2.metric("Mean Congestion", f"{preds_df['predicted_congestion'].mean():.1%}")
k3.metric("Mean Estimated Speed", f"{preds_df['estimated_speed_kmph'].mean():.1f} km/h")
k4.metric("High / Severe Segments", f"{int(preds_df['predicted_category'].isin(['High', 'Severe']).sum())} / {len(preds_df)}")

col_a, col_b = st.columns(2)
with col_a:
    st.subheader("Estimated Speed Distribution by Road Type")
    fig_speed = px.box(
        preds_df,
        x="road_type",
        y="estimated_speed_kmph",
        color="road_type",
        labels={"road_type": "Road Hierarchy", "estimated_speed_kmph": "Estimated Speed (km/h)"},
    )
    fig_speed.update_layout(height=360, showlegend=False)
    st.plotly_chart(fig_speed, use_container_width=True)

with col_b:
    st.subheader("Predicted Congestion Tier by Zone")
    fig_zone = px.histogram(
        preds_df,
        x="zone",
        color="predicted_category",
        barmode="group",
        category_orders={"predicted_category": ["Low", "Moderate", "High", "Severe"]},
        color_discrete_map={"Low": "#22c55e", "Moderate": "#eab308", "High": "#f97316", "Severe": "#ef4444"},
    )
    fig_zone.update_layout(height=360)
    st.plotly_chart(fig_zone, use_container_width=True)

st.subheader("Top 15 Most Congested Road Corridors (Predicted)")
top_congested = preds_df.sort_values("predicted_congestion", ascending=False).head(15)[
    ["road_name", "zone", "road_type", "length_km", "predicted_congestion", "predicted_category", "estimated_speed_kmph", "expected_travel_time_min"]
]
st.dataframe(top_congested, use_container_width=True, hide_index=True)

with st.expander("Model Benchmark Comparison (Chronological Holdout)"):
    st.dataframe(pd.DataFrame(bundle["comparison"]), use_container_width=True, hide_index=True)
