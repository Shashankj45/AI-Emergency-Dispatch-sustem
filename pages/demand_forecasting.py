"""Page 6: Emergency Demand Forecasting — 24h zone forecasts, hotspots, and accuracy."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from src.ui.shared import (
    get_cached_datasets,
    get_demand_bundle,
    get_demand_forecaster,
    render_simulation_banner,
)
from src.utils.validators import VALID_WEATHER_CONDITIONS

st.title("Emergency Demand Forecasting — Bengaluru Zones")
st.caption(
    "24-hour zone-level incident call volume forecasts to support proactive fleet staging and hotspot planning."
)
render_simulation_banner("Forecasts use models trained on 90-day synthetic Bengaluru hourly demand records.")

ds = get_cached_datasets()
bundle = get_demand_bundle()
forecaster = get_demand_forecaster()

c1, c2 = st.columns(2)
day_name = c1.selectbox("Forecast Day of Week", ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"], index=4)
dow = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"].index(day_name)
weather = c2.selectbox("Assumed Weather", sorted(VALID_WEATHER_CONDITIONS), index=0)
precip = {"Clear": 0.0, "Cloudy": 0.0, "Mist/Fog": 0.0, "Light Rain": 4.0, "Heavy Rain": 15.0}[weather]

fc_df = forecaster.forecast_next_24h(
    ds["historical_demand"], day_of_week=dow, weather_condition=weather, precipitation_mm=precip
)

zone_totals = fc_df.groupby("zone", as_index=False)["predicted_incidents"].sum().sort_values("predicted_incidents", ascending=False)
top_zone = zone_totals.iloc[0]
peak_row = fc_df.sort_values("predicted_incidents", ascending=False).iloc[0]

k1, k2, k3, k4 = st.columns(4)
k1.metric("Selected Model", bundle["best_model_name"])
k2.metric("24h Citywide Forecast", f"{fc_df['predicted_incidents'].sum():.1f} calls")
k3.metric("Top Hotspot Zone", f"{top_zone['zone']}", f"{top_zone['predicted_incidents']:.1f} calls / 24h")
k4.metric("Peak Hour Hotspot", f"{peak_row['zone']} @ {int(peak_row['hour']):02d}:00", f"{peak_row['predicted_incidents']:.2f} calls/h")

col_a, col_b = st.columns(2)
with col_a:
    st.subheader("24-Hour Zone-Wise Emergency Forecast")
    fig_fc = px.line(
        fc_df,
        x="hour",
        y="predicted_incidents",
        color="zone",
        markers=True,
        labels={"hour": "Forecast Hour (0-23)", "predicted_incidents": "Predicted Incidents", "zone": "Zone"},
    )
    fig_fc.update_layout(height=370)
    st.plotly_chart(fig_fc, use_container_width=True)

with col_b:
    st.subheader("Zone vs. Hour Demand Heatmap")
    heat_df = fc_df.pivot(index="zone", columns="hour", values="predicted_incidents")
    fig_heat = px.imshow(
        heat_df,
        aspect="auto",
        color_continuous_scale="YlOrRd",
        labels={"x": "Hour of Day", "y": "Zone", "color": "Predicted Calls"},
    )
    fig_heat.update_layout(height=370)
    st.plotly_chart(fig_heat, use_container_width=True)

with st.expander("Model Evaluation Metrics (Chronological Holdout)"):
    st.dataframe(pd.DataFrame(bundle["comparison"]), use_container_width=True, hide_index=True)
    st.caption(
        "Hourly zone-level incident arrivals follow low-rate Poisson stochasticity; "
        "MAE and RMSE capture expected hourly deviation across held-out days."
    )
