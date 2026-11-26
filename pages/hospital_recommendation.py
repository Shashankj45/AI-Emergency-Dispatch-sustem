"""Page 7: Hospital Recommendation Engine — Travel time, clinical capabilities, simulated capacity."""

from __future__ import annotations

import pandas as pd
import streamlit as st
from streamlit_folium import st_folium

from configs.settings import HospitalWeights
from src.evaluation.ollama_explainer import generate_grounded_explanation
from src.hospital_recommendation.recommender import HospitalRecommender
from src.route_optimization.map_visualizer import build_bengaluru_map
from src.ui.shared import (
    get_cached_datasets,
    get_road_network,
    get_traffic_predictor,
    render_simulation_banner,
)
from src.utils.validators import (
    VALID_EMERGENCY_TYPES,
    VALID_WEATHER_CONDITIONS,
    ValidationError,
    validate_bengaluru_coordinates,
)

st.title("Hospital Recommendation Engine")
st.caption(
    "Ranks Bengaluru hospitals by traffic-adjusted transport time, trauma and specialty capabilities, "
    "road distance, and simulated ER/ICU capacity."
)
render_simulation_banner(
    "Hospital ER/ICU bed counts are SIMULATED and must be confirmed with medical control prior to transport."
)

ds = get_cached_datasets()
network = get_road_network()
predictor = get_traffic_predictor()

left, right = st.columns([1, 2])
with left:
    st.subheader("Patient & Incident Parameters")
    lat_in = st.number_input("Incident Latitude (12.80 - 13.16)", value=12.9591, format="%.5f")
    lon_in = st.number_input("Incident Longitude (77.44 - 77.79)", value=77.6974, format="%.5f")
    etype = st.selectbox("Emergency Type", sorted(VALID_EMERGENCY_TYPES), index=0)
    prio = st.selectbox(
        "Priority Level",
        [1, 2, 3],
        index=0,
        format_func=lambda x: {1: "1 - Critical", 2: "2 - Urgent", 3: "3 - Standard"}[x],
    )
    hour = st.slider("Hour of Day", 0, 23, 18)
    weather = st.selectbox("Simulated Weather", sorted(VALID_WEATHER_CONDITIONS), index=0)
    require_er = st.checkbox("Require Simulated ER Beds > 0", value=True)

    with st.expander("Decision Criteria Weights"):
        w_time = st.slider("Travel Time Weight", 0.1, 0.8, 0.40, 0.05)
        w_cap = st.slider("Clinical Capability Weight", 0.1, 0.8, 0.30, 0.05)
        w_beds = st.slider("Simulated Capacity Weight", 0.0, 0.6, 0.20, 0.05)
        w_dist = st.slider("Distance Weight", 0.0, 0.5, 0.10, 0.05)

try:
    v_lat, v_lon = validate_bengaluru_coordinates(lat_in, lon_in)
except ValidationError as exc:
    st.error(f"Invalid coordinate input: {exc}")
    st.stop()

edge_preds = predictor.predict_edges(ds["road_edges"], hour=hour, day_of_week=2, weather_condition=weather)
network.apply_traffic_conditions(
    hour=hour,
    weather_condition=weather,
    edge_congestion_predictions=dict(zip(edge_preds["edge_id"], edge_preds["predicted_congestion"])),
)

weights = HospitalWeights(
    travel_time=w_time,
    capability_match=w_cap,
    simulated_capacity=w_beds,
    distance=w_dist,
)
recommender = HospitalRecommender(network, weights=weights)
recs = recommender.recommend(v_lat, v_lon, etype, prio, ds["hospitals"], require_er_bed=require_er, top_k=6)

if not recs:
    st.warning("No hospitals matched the selected constraints.")
else:
    top = recs[0]
    with right:
        st.success(
            f"**Top Recommendation:** {top.name} ({top.area}) | **Score:** {top.composite_score_100}/100 | "
            f"**Est. Travel:** {top.estimated_travel_min:.1f} min ({top.road_distance_km:.2f} km)"
        )
        expl = generate_grounded_explanation(
            "hospital",
            {
                "name": top.name,
                "trauma_level": top.trauma_level,
                "composite_score_100": top.composite_score_100,
                "estimated_travel_min": top.estimated_travel_min,
                "simulated_available_er_beds": top.simulated_available_er_beds,
                "simulated_available_icu_beds": top.simulated_available_icu_beds,
                "disclaimer": top.disclaimer,
            },
        )
        st.info(f"**Recommendation Rationale ({expl['source']}):** {expl['explanation']}")

        inc_df = pd.DataFrame(
            [
                {
                    "incident_id": "PATIENT_LOC",
                    "lat": v_lat,
                    "lon": v_lon,
                    "emergency_type": etype,
                    "priority": prio,
                    "area": "Incident Site",
                    "zone": "Bengaluru",
                    "status": "active",
                }
            ]
        )
        fmap = build_bengaluru_map(
            network=network,
            hospitals_df=ds["hospitals"],
            incidents_df=inc_df,
            routes={"hospital_leg": top.route_result},
            center=(v_lat, v_lon),
            zoom_start=12,
        )
        st_folium(fmap, width=None, height=430, returned_objects=[])

    st.subheader("Ranked Hospital Candidates (Simulated Capacity)")
    rec_df = pd.DataFrame(
        [
            {
                "Rank": r.rank,
                "Hospital": r.name,
                "Address": r.address,
                "Trauma Level": r.trauma_level,
                "Relevant Services": ", ".join(r.relevant_services[:4]),
                "Road Dist (km)": r.road_distance_km,
                "Traffic ETA (min)": r.estimated_travel_min,
                "Capability Match": f"{r.capability_match_score:.0%}",
                "Sim ER Beds": r.simulated_available_er_beds,
                "Sim ICU Beds": r.simulated_available_icu_beds,
                "Score": r.composite_score_100,
                "Explanation": r.explanation,
            }
            for r in recs
        ]
    )
    st.dataframe(rec_df, use_container_width=True, hide_index=True)
    st.caption(top.disclaimer)
