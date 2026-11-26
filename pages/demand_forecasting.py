"""Page 5: Emergency Demand Forecasting — 24h zone forecasts, hotspots, and accuracy."""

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

st.title("📈 Emergency Demand Forecast — Where Will the Next Call Come From?")

st.markdown("""
<div class="page-intro-box" style="background:#f0fdf4;color:#0f172a;border-left:5px solid #16a34a;padding:0.9rem 1.2rem;border-radius:8px;margin-bottom:0.8rem;">
<strong>What is this page?</strong><br>
This page predicts how many emergency calls are likely in each area of Bengaluru, hour by hour —
based on historical patterns, time of day, day of week, and weather.
<br><br>
<strong>Why does this help?</strong> If we know that Koramangala typically gets 5 calls between 6–8 PM on
a rainy Friday, we can station more ambulances there <em>before</em> the calls come in — not after.
<br><br>
<strong>How to use it:</strong> Select a day and weather condition to see the 24-hour forecast for each Bengaluru zone.
</div>
""", unsafe_allow_html=True)

render_simulation_banner("Forecasts use models trained on 90-day synthetic Bengaluru hourly demand records.")

ds = get_cached_datasets()
bundle = get_demand_bundle()
forecaster = get_demand_forecaster()

c1, c2 = st.columns(2)
day_name = c1.selectbox("📅 Which day do you want to forecast?", ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"], index=4)
dow = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"].index(day_name)
weather = c2.selectbox("🌦️ Expected Weather", sorted(VALID_WEATHER_CONDITIONS), index=0)
precip = {"Clear": 0.0, "Cloudy": 0.0, "Mist/Fog": 0.0, "Light Rain": 4.0, "Heavy Rain": 15.0}[weather]

fc_df = forecaster.forecast_next_24h(
    ds["historical_demand"], day_of_week=dow, weather_condition=weather, precipitation_mm=precip
)

zone_totals = fc_df.groupby("zone", as_index=False)["predicted_incidents"].sum().sort_values("predicted_incidents", ascending=False)
top_zone = zone_totals.iloc[0]
peak_row = fc_df.sort_values("predicted_incidents", ascending=False).iloc[0]

k1, k2, k3, k4 = st.columns(4)
k1.metric("🤖 AI Model Used", bundle["best_model_name"])
k2.metric("📞 Total Calls Today (Forecast)", f"{fc_df['predicted_incidents'].sum():.1f} calls")
k3.metric("🔥 Busiest Zone", f"{top_zone['zone']}", f"{top_zone['predicted_incidents']:.1f} calls / 24h")
k4.metric("⏰ Peak Hour & Zone", f"{peak_row['zone']} @ {int(peak_row['hour']):02d}:00", f"{peak_row['predicted_incidents']:.2f} calls/h")

col_a, col_b = st.columns(2)
with col_a:
    st.subheader("📈 24-Hour Forecast by Zone")
    st.caption("Each line = one Bengaluru zone. Peaks show the most likely busy periods.")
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
    st.subheader("🌡️ Demand Heatmap — Time vs Zone")
    st.caption("Darker = more calls expected. Use this to spot when and where to pre-position ambulances.")
    heat_df = fc_df.pivot(index="zone", columns="hour", values="predicted_incidents")
    fig_heat = px.imshow(
        heat_df,
        aspect="auto",
        color_continuous_scale="YlOrRd",
        labels={"x": "Hour of Day", "y": "Zone", "color": "Predicted Calls"},
    )
    fig_heat.update_layout(height=370)
    st.plotly_chart(fig_heat, use_container_width=True)

with st.expander("📊 Advanced: AI Model Accuracy Comparison (Technical Details)"):
    st.caption(
        "How different models compare on predicting hourly emergency demand. "
        "Note: emergency calls are naturally random (Poisson), so perfect accuracy isn't possible."
    )
    st.dataframe(pd.DataFrame(bundle["comparison"]), use_container_width=True, hide_index=True)
    st.caption(
        "ℹ️ Note: Hourly zone-level incident counts exhibit inherent randomness — "
        "lower R² here is expected, not a model failure."
    )
