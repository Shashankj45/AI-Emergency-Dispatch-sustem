"""Page 4: Ambulance Driver Assistance — Manual origin/destination routing and journey status."""

from __future__ import annotations

from datetime import datetime

import folium
import pandas as pd
import streamlit as st
from streamlit_folium import st_folium

from src.assessment.emergency_assessor import ASSESSMENT_CATEGORIES, map_category_to_emergency_type
from src.evaluation.ollama_explainer import generate_grounded_explanation
from src.hospital_recommendation.recommender import HospitalRecommender
from src.route_optimization.map_visualizer import build_bengaluru_map
from src.route_optimization.routing_engine import RouteOptimizer
from src.ui.shared import (
    get_cached_datasets,
    get_road_network,
    get_traffic_predictor,
    render_simulation_banner,
)
from src.utils.validators import (
    VALID_JOURNEY_STATUSES,
    VALID_WEATHER_CONDITIONS,
    ValidationError,
    validate_bengaluru_coordinates,
)
from src.workflow.emergency_workflow import advance_mission_journey, list_missions

st.title("Ambulance Driver Assistance Terminal")
st.caption(
    "Pre-departure route guidance, up to three valid traffic-aware corridor options, hospital recommendations, "
    "and journey status updates. Uses manual location selection or map clicks only (no browser GPS tracking)."
)
render_simulation_banner(
    "Driver terminal (demonstration role switch only, not access control). "
    "Traffic weights, travel times, and hospital bed counts are simulated estimates."
)

ds = get_cached_datasets()
network = get_road_network()
predictor = get_traffic_predictor()

nodes_df = ds["road_nodes"].sort_values(["is_major_junction", "name"], ascending=[False, True])
landmark_map = {
    f"{r.name} ({r.zone})": (float(r.lat), float(r.lon), str(r.name))
    for r in nodes_df.itertuples(index=False)
}
landmark_names = list(landmark_map.keys())

if "driver_start_lat" not in st.session_state:
    st.session_state["driver_start_lat"] = 12.9780
    st.session_state["driver_start_lon"] = 77.6410
    st.session_state["driver_start_label"] = "Indiranagar 100ft EMS"
if "driver_dest_lat" not in st.session_state:
    st.session_state["driver_dest_lat"] = 12.9352
    st.session_state["driver_dest_lon"] = 77.6245
    st.session_state["driver_dest_label"] = "Koramangala Sony Signal"

missions = list_missions(active_only=True, limit=25)
active_incidents = ds["emergency_incidents"][ds["emergency_incidents"]["status"] == "active"].reset_index(drop=True)

source_options = ["Manual Origin & Destination Entry"]
if missions:
    source_options.insert(0, "Assigned Dispatched Mission")
if not active_incidents.empty:
    source_options.append("Sample Active Incident")

st.subheader("1. Assigned Emergency & Trip Setup")
trip_source = st.radio(
    "Trip Source",
    source_options,
    horizontal=True,
)

selected_mission = None
selected_category = "Road accident"
selected_priority = 1
mission_hospital_id = None

if trip_source == "Assigned Dispatched Mission" and missions:
    mission_opts = {
        f"{m['mission_id']} | {m['emergency_category']} (P{m['priority']}) -> {m['dest_label']} [{m['journey_status']}]": m
        for m in missions
    }
    chosen_m_key = st.selectbox("Select Active Mission", list(mission_opts.keys()))
    selected_mission = mission_opts[chosen_m_key]
    selected_category = str(selected_mission["emergency_category"])
    selected_priority = int(selected_mission["priority"])
    mission_hospital_id = selected_mission.get("confirmed_hospital_id") or selected_mission.get("recommended_hospital_id")

    st.info(
        f"**Incident:** `{selected_mission['incident_id']}` | "
        f"**Category:** {selected_category} ({selected_mission['urgency_tier']}) | "
        f"**Unit:** {selected_mission.get('assigned_ambulance_id') or 'Pending'} | "
        f"**Destination:** {selected_mission['dest_label']} | "
        f"**Status:** `{selected_mission['journey_status']}`"
    )
    if selected_mission.get("origin_lat") and selected_mission.get("origin_lon"):
        st.session_state["driver_start_lat"] = float(selected_mission["origin_lat"])
        st.session_state["driver_start_lon"] = float(selected_mission["origin_lon"])
        st.session_state["driver_start_label"] = str(selected_mission.get("origin_label") or "Assigned Ambulance Station")
    st.session_state["driver_dest_lat"] = float(selected_mission["dest_lat"])
    st.session_state["driver_dest_lon"] = float(selected_mission["dest_lon"])
    st.session_state["driver_dest_label"] = str(selected_mission["dest_label"])

elif trip_source == "Sample Active Incident" and not active_incidents.empty:
    inc_map = {
        f"{r.incident_id} | P{r.priority} {r.emergency_type} @ {r.area} ({r.zone})": r
        for r in active_incidents.itertuples(index=False)
    }
    inc_key = st.selectbox("Sample Incident", list(inc_map.keys()))
    inc_row = inc_map[inc_key]
    st.session_state["driver_dest_lat"] = float(inc_row.lat)
    st.session_state["driver_dest_lon"] = float(inc_row.lon)
    st.session_state["driver_dest_label"] = f"{inc_row.area} ({inc_row.zone})"
    selected_priority = int(inc_row.priority)
    selected_category = {
        "Trauma/RTA": "Road accident",
        "Cardiac": "Cardiac emergency",
        "Stroke": "Stroke symptoms",
        "Respiratory": "Breathing difficulty",
        "Burn": "Burns",
    }.get(str(inc_row.emergency_type), "Other medical emergency")

col_start, col_dest = st.columns(2)

with col_start:
    st.markdown("#### Starting Location (Manual Entry)")
    start_entry_mode = st.radio(
        "Start Input Method",
        ["Bengaluru Landmark", "Coordinates"],
        horizontal=True,
        key="start_mode",
    )
    if start_entry_mode == "Bengaluru Landmark":
        chosen_start_lm = st.selectbox("Starting Landmark", landmark_names, index=12, key="drv_start_lm")
        s_lat, s_lon, s_name = landmark_map[chosen_start_lm]
        if selected_mission is None:
            st.session_state["driver_start_lat"] = s_lat
            st.session_state["driver_start_lon"] = s_lon
            st.session_state["driver_start_label"] = s_name
    else:
        st.session_state["driver_start_lat"] = st.number_input(
            "Start Latitude (12.80 - 13.16)",
            value=float(st.session_state["driver_start_lat"]),
            format="%.5f",
            key="drv_s_lat_num",
        )
        st.session_state["driver_start_lon"] = st.number_input(
            "Start Longitude (77.44 - 77.79)",
            value=float(st.session_state["driver_start_lon"]),
            format="%.5f",
            key="drv_s_lon_num",
        )

with col_dest:
    st.markdown("#### Emergency Destination (Manual Entry)")
    dest_entry_mode = st.radio(
        "Destination Input Method",
        ["Bengaluru Landmark", "Coordinates"],
        horizontal=True,
        key="dest_mode",
    )
    if dest_entry_mode == "Bengaluru Landmark" and selected_mission is None:
        chosen_dest_lm = st.selectbox("Destination Landmark", landmark_names, index=min(42, len(landmark_names) - 1), key="drv_dest_lm")
        d_lat, d_lon, d_name = landmark_map[chosen_dest_lm]
        st.session_state["driver_dest_lat"] = d_lat
        st.session_state["driver_dest_lon"] = d_lon
        st.session_state["driver_dest_label"] = d_name
    else:
        st.session_state["driver_dest_lat"] = st.number_input(
            "Destination Latitude (12.80 - 13.16)",
            value=float(st.session_state["driver_dest_lat"]),
            format="%.5f",
            key="drv_d_lat_num",
        )
        st.session_state["driver_dest_lon"] = st.number_input(
            "Destination Longitude (77.44 - 77.79)",
            value=float(st.session_state["driver_dest_lon"]),
            format="%.5f",
            key="drv_d_lon_num",
        )

    if selected_mission is None:
        selected_category = st.selectbox("Emergency Category", list(ASSESSMENT_CATEGORIES), index=0, key="drv_ecat")
        selected_priority = st.selectbox(
            "Urgency Level",
            [1, 2, 3],
            index=0,
            format_func=lambda p: {1: "Priority 1 - Time-Critical", 2: "Priority 2 - Urgent", 3: "Priority 3 - Standard"}[p],
            key="drv_eprio",
        )

c_map_mode, c_hr, c_wx = st.columns([2, 1, 1])
map_click_target = c_map_mode.radio(
    "Map Click Target",
    ["Off (View Only)", "Set Start Location", "Set Destination"],
    horizontal=True,
)
sim_hour = c_hr.slider("Departure Hour", 0, 23, datetime.now().hour if 0 <= datetime.now().hour <= 23 else 18)
sim_weather = c_wx.selectbox("Simulated Weather", sorted(VALID_WEATHER_CONDITIONS), index=0)

try:
    start_lat, start_lon = validate_bengaluru_coordinates(
        st.session_state["driver_start_lat"], st.session_state["driver_start_lon"]
    )
    dest_lat, dest_lon = validate_bengaluru_coordinates(
        st.session_state["driver_dest_lat"], st.session_state["driver_dest_lon"]
    )
except ValidationError as exc:
    st.error(f"Invalid Bengaluru location coordinates: {exc}")
    st.stop()

precip = {"Clear": 0.0, "Cloudy": 0.0, "Mist/Fog": 0.0, "Light Rain": 4.0, "Heavy Rain": 15.0}[sim_weather]
vis = {"Clear": 10.5, "Cloudy": 8.5, "Mist/Fog": 2.8, "Light Rain": 5.5, "Heavy Rain": 2.5}[sim_weather]
edge_preds = predictor.predict_edges(
    ds["road_edges"], hour=sim_hour, day_of_week=2, weather_condition=sim_weather, precipitation_mm=precip, visibility_km=vis
)
network.apply_traffic_conditions(
    hour=sim_hour,
    weather_condition=sim_weather,
    edge_congestion_predictions=dict(zip(edge_preds["edge_id"], edge_preds["predicted_congestion"])),
)

router = RouteOptimizer(network)
top_routes = router.recommend_top_three_routes(start_lat, start_lon, dest_lat, dest_lon)

st.divider()
st.subheader("2. Top Valid Route Options (Simulated Traffic)")

if not top_routes:
    st.error("No valid open road routes found between these coordinates under current network constraints.")
else:
    best = top_routes[0]
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Origin", st.session_state["driver_start_label"][:22])
    k2.metric("Destination", st.session_state["driver_dest_label"][:22])
    k3.metric("Recommended Distance", f"{best.distance_km:.2f} km", f"{len(top_routes)} valid route(s)")
    k4.metric("Estimated Travel Time", f"{best.estimated_travel_time_min:.1f} min", f"{best.congestion_label} ({best.traffic_congestion_pct:.0f}%)")

    st.caption(
        f"**Estimated Arrival:** {best.estimated_arrival_time} | "
        "Estimates reflect simulated traffic conditions and are not guaranteed."
    )
    alt_note = (
        f"Compared against {len(top_routes) - 1} alternative route(s); next fastest is "
        f"{top_routes[1].estimated_travel_time_min:.1f} min ({top_routes[1].distance_km:.2f} km)."
        if len(top_routes) > 1
        else "Only 1 valid open route exists under current road conditions."
    )
    route_expl = generate_grounded_explanation(
        "route",
        {
            "strategy_name": best.strategy_name,
            "algorithm": best.algorithm,
            "distance_km": best.distance_km,
            "estimated_travel_time_min": best.estimated_travel_time_min,
            "congestion_label": best.congestion_label,
            "traffic_congestion_pct": best.traffic_congestion_pct,
            "comparison_note": alt_note,
        },
    )
    st.info(f"**Route Selection Rationale ({route_expl['source']}):** {route_expl['explanation']}")

    route_cols = st.columns(len(top_routes))
    for col, opt in zip(route_cols, top_routes):
        with col:
            badge = "RECOMMENDED" if opt.is_recommended else f"ALTERNATIVE #{opt.rank}"
            body = (
                f"**Route {opt.rank} ({badge})**  \n"
                f"**Strategy:** {opt.strategy_name}  \n"
                f"**Distance:** {opt.distance_km:.2f} km  \n"
                f"**Est. Time:** {opt.estimated_travel_time_min:.1f} min  \n"
                f"**Traffic:** {opt.congestion_label} ({opt.traffic_congestion_pct:.0f}%)  \n"
                f"**Est. ETA:** {opt.estimated_arrival_time}"
            )
            if opt.is_recommended:
                st.success(body)
            else:
                st.info(body)
            if opt.road_names:
                st.caption("Corridors: " + " -> ".join(opt.road_names[:4]) + ("..." if len(opt.road_names) > 4 else ""))

    routes_dict = {opt.route_key: opt.route_result for opt in top_routes}
    inc_df = pd.DataFrame(
        [
            {
                "incident_id": selected_mission["incident_id"] if selected_mission else "EMERGENCY_DEST",
                "lat": dest_lat,
                "lon": dest_lon,
                "emergency_type": map_category_to_emergency_type(selected_category),
                "priority": selected_priority,
                "area": st.session_state["driver_dest_label"],
                "zone": "Bengaluru",
                "status": "active",
            }
        ]
    )
    fmap = build_bengaluru_map(
        network=network,
        hospitals_df=ds["hospitals"],
        incidents_df=inc_df,
        routes=routes_dict,
        show_road_congestion=True,
        center=((start_lat + dest_lat) / 2.0, (start_lon + dest_lon) / 2.0),
        zoom_start=12,
    )
    folium.Marker(
        location=[start_lat, start_lon],
        tooltip=f"Start: {st.session_state['driver_start_label']}",
        popup=f"<b>Start Location</b><br>{st.session_state['driver_start_label']}",
        icon=folium.Icon(color="green", icon="play", prefix="glyphicon"),
    ).add_to(fmap)

    map_state = st_folium(fmap, width=None, height=460, returned_objects=["last_clicked"], key="driver_map")
    if map_click_target != "Off (View Only)" and map_state and map_state.get("last_clicked"):
        clat = float(map_state["last_clicked"]["lat"])
        clon = float(map_state["last_clicked"]["lng"])
        try:
            v_clat, v_clon = validate_bengaluru_coordinates(clat, clon)
            if map_click_target == "Set Start Location":
                st.session_state["driver_start_lat"] = v_clat
                st.session_state["driver_start_lon"] = v_clon
                st.session_state["driver_start_label"] = f"Map Point ({v_clat:.4f}, {v_clon:.4f})"
            else:
                st.session_state["driver_dest_lat"] = v_clat
                st.session_state["driver_dest_lon"] = v_clon
                st.session_state["driver_dest_label"] = f"Map Point ({v_clat:.4f}, {v_clon:.4f})"
            st.rerun()
        except ValidationError as exc:
            st.warning(f"Selected point is outside Bengaluru bounds: {exc}")

st.divider()
st.subheader("3. Recommended Destination Hospitals (Simulated Capacity)")
recommender = HospitalRecommender(network)
hosp_recs = recommender.recommend(dest_lat, dest_lon, selected_category, selected_priority, ds["hospitals"], top_k=3)

if hosp_recs:
    hosp_df = pd.DataFrame(
        [
            {
                "Rank": h.rank,
                "Hospital": f"{h.name} [CONFIRMED]" if (mission_hospital_id and h.hospital_id == mission_hospital_id) else h.name,
                "Address": h.address,
                "Distance (km)": h.road_distance_km,
                "Est. Time (min)": h.estimated_travel_min,
                "Services": ", ".join(h.relevant_services[:4]),
                "Sim ER / ICU": f"{h.simulated_available_er_beds} / {h.simulated_available_icu_beds}",
            }
            for h in hosp_recs
        ]
    )
    st.dataframe(hosp_df, use_container_width=True, hide_index=True)
    st.caption(hosp_recs[0].disclaimer)

if selected_mission is not None:
    st.divider()
    st.subheader("4. Journey Status Update")
    current_status = str(selected_mission["journey_status"])
    idx = VALID_JOURNEY_STATUSES.index(current_status) if current_status in VALID_JOURNEY_STATUSES else 1
    c_stat, c_note, c_btn = st.columns([2, 2, 1])
    new_stat = c_stat.selectbox("Journey Status", VALID_JOURNEY_STATUSES, index=idx, key="drv_stat_sel")
    stat_note = c_note.text_input("Optional Handover / Route Note", value="", key="drv_stat_note")
    if c_btn.button("Update Status", type="primary"):
        advance_mission_journey(selected_mission["mission_id"], new_stat, notes=stat_note or None)
        st.success(f"Mission `{selected_mission['mission_id']}` status updated to **{new_stat}**.")
        st.rerun()
