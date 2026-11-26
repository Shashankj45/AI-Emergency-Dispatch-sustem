"""Page 3: Intelligent Ambulance Dispatch — Emergency Assessment, Allocation & Monitoring."""

from __future__ import annotations

import pandas as pd
import streamlit as st
from streamlit_folium import st_folium

from src.assessment.emergency_assessor import (
    AFFECTED_COUNT_OPTIONS,
    ASSESSMENT_CATEGORIES,
    BREATHING_OPTIONS,
    CONSCIOUSNESS_OPTIONS,
    INJURY_OPTIONS,
    REPORTED_SEVERITY_OPTIONS,
    assess_emergency,
)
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
from src.workflow.emergency_workflow import (
    advance_mission_journey,
    confirm_hospital_for_mission,
    execute_integrated_dispatch_workflow,
    list_missions,
)

st.title("🚑 Intelligent Ambulance Dispatch & Incident Management")

st.markdown(
    """
<div class="page-intro-box" style="background:#fef9c3;color:#0f172a;border-left:5px solid #ca8a04;padding:0.9rem 1.2rem;border-radius:8px;margin-bottom:0.8rem;">
<strong>What is this page?</strong><br>
Report emergencies with structured, non-diagnostic assessment, dispatch the best available ambulance
using traffic-aware routing &amp; capability matching, recommend suitable hospitals, and monitor active missions.
<br><br>
<strong>Safety Rule:</strong> Incomplete or <em>Unknown</em> caller information never delays ambulance dispatch.
</div>
""",
    unsafe_allow_html=True,
)

render_simulation_banner(
    "Public Dispatcher role view (demonstration only — not secure access control). "
    "Fleet availability, traffic, and hospital capacities are simulated."
)

ds = get_cached_datasets()
network = get_road_network()
predictor = get_traffic_predictor()

nodes_df = ds["road_nodes"].sort_values(["is_major_junction", "name"], ascending=[False, True])
landmark_map = {
    f"{r.name} ({r.zone})": (float(r.lat), float(r.lon), str(r.name))
    for r in nodes_df.itertuples(index=False)
}
landmark_keys = list(landmark_map.keys())

tab_workflow, tab_single, tab_multi, tab_monitor = st.tabs(
    [
        "🆘 Report & Dispatch Mission",
        "⚡ Quick Single-Incident Preview",
        "🚨 Multi-Incident Global Optimization",
        "📡 Dispatch Monitoring & Fleet",
    ]
)

# =====================================================================
# TAB 1: Integrated Emergency Assessment + Dispatch + Hospital Workflow
# =====================================================================
with tab_workflow:
    st.subheader("1. 📝 Structured Emergency Assessment & Location Entry")
    left_w, right_w = st.columns([1.15, 1.35])

    with left_w:
        loc_mode = st.radio(
            "Emergency Location Method",
            ["Select Bengaluru Landmark", "Enter Custom Coordinates"],
            horizontal=True,
            key="wf_loc_mode",
        )
        if loc_mode == "Select Bengaluru Landmark":
            chosen_lm = st.selectbox("Emergency Area / Landmark", landmark_keys, index=min(42, len(landmark_keys) - 1), key="wf_lm")
            wf_lat, wf_lon, wf_label = landmark_map[chosen_lm]
        else:
            wf_label = st.text_input("Location Description", value="Custom Bengaluru Location", key="wf_lbl")
            wf_lat = st.number_input("Latitude (12.80–13.16)", value=12.9352, format="%.5f", key="wf_lat")
            wf_lon = st.number_input("Longitude (77.44–77.79)", value=77.6245, format="%.5f", key="wf_lon")

        e_cat = st.selectbox("Emergency Category", list(ASSESSMENT_CATEGORIES), index=0, key="wf_ecat")
        symptoms = st.multiselect(
            "Reported Symptoms (Optional — Unknown allowed)",
            ["Chest discomfort", "Difficulty breathing", "Severe bleeding", "Dizziness / slurred speech", "Burn injury", "Loss of consciousness", "Fracture / severe pain", "Unknown"],
            default=[],
            key="wf_symp",
        )
        c_a, c_b = st.columns(2)
        cons_status = c_a.selectbox("Consciousness Status", CONSCIOUSNESS_OPTIONS, index=3, key="wf_cons")
        breath_diff = c_b.selectbox("Breathing Difficulty", BREATHING_OPTIONS, index=3, key="wf_brth")
        c_c, c_d = st.columns(2)
        vis_inj = c_c.selectbox("Visible Injuries", INJURY_OPTIONS, index=5, key="wf_inj")
        aff_cnt = c_d.selectbox("Affected People", AFFECTED_COUNT_OPTIONS, index=3, key="wf_aff")
        rep_sev = st.selectbox("Reported Severity", REPORTED_SEVERITY_OPTIONS, index=3, key="wf_sev")

        c_hr, c_wx = st.columns(2)
        wf_hour = c_hr.slider("Dispatch Hour", 0, 23, 18, key="wf_hr")
        wf_weather = c_wx.selectbox("Simulated Weather", sorted(VALID_WEATHER_CONDITIONS), index=0, key="wf_wx")

        # Live transparent rule-based assessment preview
        preview_assess = assess_emergency(
            emergency_category=e_cat,
            reported_symptoms=symptoms,
            consciousness_status=cons_status,
            breathing_difficulty=breath_diff,
            visible_injuries=vis_inj,
            affected_people=aff_cnt,
            reported_severity=rep_sev,
        )
        st.info(
            f"**Categorization Preview:** `{preview_assess.urgency_tier}` | "
            f"**Engine Type:** `{preview_assess.mapped_emergency_type}` | "
            f"**Required Hospital Services:** {', '.join(preview_assess.required_hospital_services)}  \n"
            f"*{preview_assess.disclaimer}*"
        )
        dispatch_clicked = st.button("🚀 Dispatch Best Ambulance & Create Mission", type="primary", use_container_width=True)

    try:
        v_wf_lat, v_wf_lon = validate_bengaluru_coordinates(wf_lat, wf_lon)
    except ValidationError as exc:
        st.error(f"Invalid Bengaluru coordinates: {exc}")
        st.stop()

    edge_preds_wf = predictor.predict_edges(ds["road_edges"], hour=wf_hour, day_of_week=2, weather_condition=wf_weather)
    network.apply_traffic_conditions(
        hour=wf_hour,
        weather_condition=wf_weather,
        edge_congestion_predictions=dict(zip(edge_preds_wf["edge_id"], edge_preds_wf["predicted_congestion"])),
    )

    if dispatch_clicked:
        pkg = execute_integrated_dispatch_workflow(
            network=network,
            ambulances_df=ds["ambulances"],
            hospitals_df=ds["hospitals"],
            dest_label=wf_label,
            dest_lat=v_wf_lat,
            dest_lon=v_wf_lon,
            emergency_category=e_cat,
            reported_symptoms=symptoms,
            consciousness_status=cons_status,
            breathing_difficulty=breath_diff,
            visible_injuries=vis_inj,
            affected_people=aff_cnt,
            reported_severity=rep_sev,
            role_label="Dispatcher",
        )
        st.session_state["last_workflow_pkg"] = pkg
        st.session_state["last_workflow_lat"] = v_wf_lat
        st.session_state["last_workflow_lon"] = v_wf_lon

    with right_w:
        pkg = st.session_state.get("last_workflow_pkg")
        if pkg is None:
            st.markdown("#### ℹ️ Dispatch Summary Will Appear Here")
            st.caption(
                "Fill out whatever emergency details are known on the left (missing fields default safely to Unknown) "
                "and click **Dispatch Best Ambulance & Create Mission** to run allocation, top-3 route selection, "
                "and hospital matching."
            )
            with st.expander("Rules That Will Evaluate This Emergency"):
                for rule in preview_assess.triggered_rules:
                    st.write(f"- {rule}")
        else:
            st.success(
                f"**Mission `{pkg.mission_id}` Created (`{pkg.journey_status}`)**  \n"
                f"**Emergency:** {pkg.assessment.emergency_category} — `{pkg.assessment.urgency_tier}`"
            )
            if pkg.assigned_ambulance:
                amb = pkg.assigned_ambulance
                st.success(
                    f"🚑 **Allocated Ambulance:** `{amb.ambulance_id}` ({amb.call_sign}, {amb.unit_type}) | "
                    f"**AI Score:** {amb.composite_score_100}/100 | "
                    f"**Est. Arrival:** {amb.estimated_travel_min:.1f} min ({amb.road_distance_km:.2f} km)"
                )
                wf_expl = generate_grounded_explanation(
                    "dispatch",
                    {
                        "ambulance_id": amb.ambulance_id,
                        "unit_type": amb.unit_type,
                        "composite_score_100": amb.composite_score_100,
                        "estimated_travel_min": amb.estimated_travel_min,
                        "road_distance_km": amb.road_distance_km,
                        "route_avg_congestion": f"{amb.route_avg_congestion:.0%}",
                        "explanation": amb.explanation,
                    },
                )
                st.info(f"**Decision Rationale ({wf_expl['source']}):** {wf_expl['explanation']}")

                if pkg.top_three_routes:
                    st.markdown("**Top Valid Routes Shared to Driver Assistance:**")
                    r_df = pd.DataFrame(
                        [
                            {
                                "Rank": r.rank,
                                "Strategy": r.strategy_name,
                                "Distance (km)": r.distance_km,
                                "Est. Time (min)": r.estimated_travel_time_min,
                                "Traffic": f"{r.congestion_label} ({r.traffic_congestion_pct:.0f}%)",
                            }
                            for r in pkg.top_three_routes
                        ]
                    )
                    st.dataframe(r_df, use_container_width=True, hide_index=True)

            if pkg.recommended_hospitals:
                st.markdown("**🏥 Top Recommended Hospitals (Simulated Capacity — Confirm Before Transport):**")
                h_choices = {
                    f"#{h.rank} {h.name} | {h.estimated_travel_min:.1f} min | {', '.join(h.relevant_services[:3])} | Sim ER/ICU: {h.simulated_available_er_beds}/{h.simulated_available_icu_beds}": h
                    for h in pkg.recommended_hospitals[:3]
                }
                chosen_h_lbl = st.selectbox("Confirm Destination Hospital", list(h_choices.keys()), key="wf_confirm_hosp_sel")
                if st.button("✅ Confirm Selected Hospital for Mission", key="wf_confirm_hosp_btn"):
                    h_obj = h_choices[chosen_h_lbl]
                    confirm_hospital_for_mission(pkg.mission_id, h_obj.hospital_id, role_label="Dispatcher")
                    st.success(f"Confirmed **{h_obj.name}** for mission `{pkg.mission_id}`.")


# =====================================================================
# TAB 2: Quick Single-Incident Simulation Preview (Existing Feature)
# =====================================================================
with tab_single:
    left, right = st.columns([1, 2])
    with left:
        st.subheader("📍 Incident Parameters")
        mode = st.radio("Incident Source", ["Pick from Active Incidents", "Enter Custom Location"], horizontal=True)
        active_inc = ds["emergency_incidents"][ds["emergency_incidents"]["status"] == "active"].reset_index(drop=True)

        if mode == "Pick from Active Incidents" and not active_inc.empty:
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

        hour = st.slider("🕐 Hour of Emergency", 0, 23, 18, key="disp_hr")
        weather = st.selectbox("🌦️ Simulated Weather", sorted(VALID_WEATHER_CONDITIONS), key="disp_wx")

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
        with right:
            st.success(
                f"✅ **Best Ambulance:** {best.ambulance_id} ({best.call_sign}, {best.unit_type}) | "
                f"**AI Score:** {best.composite_score_100}/100 | **Estimated Arrival:** {best.estimated_travel_min:.1f} min "
                f"({best.road_distance_km:.2f} km away)"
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
            st_folium(fmap, width=None, height=420, returned_objects=[])

        st.subheader("📋 Top 5 Ranked Ambulance Candidates")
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

# =====================================================================
# TAB 3: Simultaneous Multi-Incident Global Optimization
# =====================================================================
with tab_multi:
    st.subheader("🆘 Multiple Emergencies — Smart Global Assignment (No Double-Assignment)")
    st.markdown(
        "Assigns unique ambulances globally across simultaneous emergencies using Hungarian optimization — "
        "guaranteeing an ambulance cannot be assigned to multiple active incidents."
    )
    n_batch = st.slider("How many simultaneous incidents?", 3, 20, 8)
    batch_inc = ds["emergency_incidents"].tail(n_batch).copy()
    multi_assign = dispatcher.allocate_multi_incident(batch_inc, ds["ambulances"])
    assign_df = pd.DataFrame([a.__dict__ for a in multi_assign])
    st.dataframe(assign_df, use_container_width=True, hide_index=True)

# =====================================================================
# TAB 4: Dispatch Monitoring & Active Missions
# =====================================================================
with tab_monitor:
    st.subheader("📡 Active Missions & Fleet Monitoring")
    c_f1, c_f2, c_f3 = st.columns(3)
    amb_df = ds["ambulances"]
    c_f1.metric("Available Ambulances (Base Fleet)", int((amb_df["status"] == "available").sum()), f"Total: {len(amb_df)}")
    c_f2.metric("On Mission (Base Snapshot)", int((amb_df["status"] == "on_mission").sum()))
    c_f3.metric("Maintenance", int((amb_df["status"] == "maintenance").sum()))

    active_missions = list_missions(active_only=True, limit=50)
    if not active_missions:
        st.info("No active dispatcher-created missions yet. Create one in **Report & Dispatch Mission**.")
    else:
        mdf = pd.DataFrame(active_missions)[
            [
                "mission_id",
                "incident_id",
                "emergency_category",
                "priority",
                "dest_label",
                "assigned_ambulance_id",
                "recommended_hospital_id",
                "confirmed_hospital_id",
                "estimated_travel_min",
                "journey_status",
            ]
        ]
        st.dataframe(mdf, use_container_width=True, hide_index=True)

        sel_m = st.selectbox("Manage Active Mission Status", [m["mission_id"] for m in active_missions], key="mon_sel_m")
        c_s1, c_s2 = st.columns(2)
        if c_s1.button("Mark Completed (Release Ambulance)", key="mon_comp_btn"):
            advance_mission_journey(sel_m, "Completed", notes="Completed from Dispatch Monitor")
            st.success(f"Mission `{sel_m}` marked Completed and ambulance released.")
            st.rerun()
        if c_s2.button("Mark Cancelled (Release Ambulance)", key="mon_canc_btn"):
            advance_mission_journey(sel_m, "Cancelled", notes="Cancelled from Dispatch Monitor")
            st.warning(f"Mission `{sel_m}` marked Cancelled and ambulance released.")
            st.rerun()
