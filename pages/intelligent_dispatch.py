"""Page 3: Intelligent Dispatch — Single & Multi-incident ambulance allocation."""

from __future__ import annotations

from datetime import datetime, timezone

import pandas as pd
import streamlit as st
from streamlit_folium import st_folium

from database.schema import DispatchLog, get_session
from src.dispatch_optimization.allocator import AmbulanceDispatcher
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

st.title("Intelligent Ambulance Dispatch Engine")
render_simulation_banner("Ambulance availability and traffic weights are simulated for decision-support research.")

ds = get_cached_datasets()
network = get_road_network()
predictor = get_traffic_predictor()

tab_single, tab_multi = st.tabs(["Single Incident Dispatch", "Simultaneous Multi-Incident Allocation"])

with tab_single:
    left, right = st.columns([1, 2])
    with left:
        st.subheader("Incident Parameters")
        mode = st.radio("Incident Source", ["Select Active Incident", "Custom Coordinates"], horizontal=True)
        active_inc = ds["emergency_incidents"][ds["emergency_incidents"]["status"] == "active"].reset_index(drop=True)

        if mode == "Select Active Incident" and not active_inc.empty:
            inc_opts = {
                f"{r.incident_id} | P{r.priority} {r.emergency_type} @ {r.area} ({r.zone})": r
                for r in active_inc.itertuples(index=False)
            }
            chosen_lbl = st.selectbox("Active Incident", list(inc_opts.keys()))
            chosen = inc_opts[chosen_lbl]
            inc_id = str(chosen.incident_id)
            lat_in, lon_in = float(chosen.lat), float(chosen.lon)
            etype = str(chosen.emergency_type)
            prio = int(chosen.priority)
        else:
            inc_id = "CUSTOM_INC_01"
            lat_in = st.number_input("Latitude (12.80 - 13.16)", value=12.9352, format="%.5f")
            lon_in = st.number_input("Longitude (77.44 - 77.79)", value=77.6245, format="%.5f")
            etype = st.selectbox("Emergency Type", sorted(VALID_EMERGENCY_TYPES))
            prio = st.selectbox("Priority (1=Critical, 3=Standard)", [1, 2, 3], index=0)

        hour = st.slider("Dispatch Hour", 0, 23, 18, key="disp_hr")
        weather = st.selectbox("Simulated Weather", sorted(VALID_WEATHER_CONDITIONS), key="disp_wx")
        log_to_db = st.checkbox("Record dispatch simulation to SQLite log", value=False)

    try:
        v_lat, v_lon = validate_bengaluru_coordinates(lat_in, lon_in)
    except ValidationError as exc:
        st.error(f"Invalid coordinates: {exc}")
        st.stop()

    edge_preds = predictor.predict_edges(ds["road_edges"], hour=hour, day_of_week=2, weather_condition=weather)
    network.apply_traffic_conditions(
        hour=hour,
        weather_condition=weather,
        edge_congestion_predictions=dict(zip(edge_preds["edge_id"], edge_preds["predicted_congestion"])),
    )

    dispatcher = AmbulanceDispatcher(network)
    ranked = dispatcher.rank_ambulances(v_lat, v_lon, etype, prio, ds["ambulances"], top_k=5)

    hosp_rec = HospitalRecommender(network)
    top_hosps = hosp_rec.recommend(v_lat, v_lon, etype, prio, ds["hospitals"], top_k=3)

    if not ranked:
        st.warning("No available ambulances could reach this incident under current constraints.")
    else:
        best = ranked[0]
        if log_to_db:
            with get_session() as sess:
                sess.add(
                    DispatchLog(
                        created_at=datetime.now(timezone.utc).isoformat(),
                        incident_id=inc_id,
                        ambulance_id=best.ambulance_id,
                        hospital_id=top_hosps[0].hospital_id if top_hosps else None,
                        estimated_travel_min=best.estimated_travel_min,
                        estimated_distance_km=best.road_distance_km,
                        dispatch_score=best.composite_score_100,
                        rationale=best.explanation,
                        is_simulation=True,
                    )
                )

        with right:
            st.success(
                f"**Recommended Unit:** {best.ambulance_id} ({best.call_sign}, {best.unit_type}) | "
                f"**Score:** {best.composite_score_100}/100 | **ETA:** {best.estimated_travel_min:.1f} min "
                f"({best.road_distance_km:.2f} km)"
            )
            expl = generate_grounded_explanation(
                "dispatch",
                {
                    "ambulance_id": best.ambulance_id,
                    "unit_type": best.unit_type,
                    "composite_score_100": best.composite_score_100,
                    "estimated_travel_min": best.estimated_travel_min,
                    "road_distance_km": best.road_distance_km,
                    "route_avg_congestion": f"{best.route_avg_congestion:.0%}",
                    "explanation": best.explanation,
                },
            )
            st.info(f"**Decision Rationale ({expl['source']}):** {expl['explanation']}")

            routes = {"traffic_aware": best.route_result}
            if top_hosps:
                routes["hospital_leg"] = top_hosps[0].route_result

            inc_marker_df = pd.DataFrame(
                [
                    {
                        "incident_id": inc_id,
                        "lat": v_lat,
                        "lon": v_lon,
                        "emergency_type": etype,
                        "priority": prio,
                        "area": "Selected Location",
                        "zone": "Bengaluru",
                        "status": "active",
                    }
                ]
            )
            fmap = build_bengaluru_map(
                network=network,
                hospitals_df=ds["hospitals"],
                ambulances_df=ds["ambulances"],
                incidents_df=inc_marker_df,
                routes=routes,
                center=(v_lat, v_lon),
                zoom_start=13,
            )
            st_folium(fmap, width=None, height=430, returned_objects=[])

        st.subheader("Top 5 Ranked Ambulance Candidates")
        table_df = pd.DataFrame(
            [
                {
                    "Rank": c.rank,
                    "Ambulance ID": c.ambulance_id,
                    "Unit Type": c.unit_type,
                    "Zone": c.zone,
                    "Geo Dist (km)": c.straight_line_km,
                    "Road Dist (km)": c.road_distance_km,
                    "Traffic ETA (min)": c.estimated_travel_min,
                    "Route Congestion": f"{c.route_avg_congestion:.0%}",
                    "Capability Fit": f"{c.capability_fit:.0%}",
                    "Composite Score": c.composite_score_100,
                    "Explanation": c.explanation,
                }
                for c in ranked
            ]
        )
        st.dataframe(table_df, use_container_width=True, hide_index=True)

with tab_multi:
    st.subheader("Simultaneous Multi-Incident Global Optimization (No Double-Assignment)")
    n_batch = st.slider("Number of Simultaneous Active Incidents", 3, 20, 8)
    batch_inc = ds["emergency_incidents"].tail(n_batch).copy()
    multi_assign = dispatcher.allocate_multi_incident(batch_inc, ds["ambulances"])
    assign_df = pd.DataFrame([a.__dict__ for a in multi_assign])
    st.dataframe(assign_df, use_container_width=True, hide_index=True)
