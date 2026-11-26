"""Unified 12-step emergency workflow engine with SQLite transactional integrity.

Uses public role identification labels ('Dispatcher' / 'Driver') for demonstration
purposes only — NOT secure access control.

Connects:
1. Emergency incident reported & destination validated
2. Structured emergency information assessed (non-diagnostic, never delays dispatch)
3. Mission created in SQLite (`emergency_missions`)
4. Available ambulances evaluated excluding active mission units
5. Multi-criteria dispatch selects best ambulance (prevents duplicate assignments)
6. Top-3 valid routes generated for the Driver Assistance dashboard
7. Hospital recommendation matched to emergency capabilities
8. Dispatcher confirms hospital destination (decision-support)
9. Driver / Dispatcher updates journey status (`Dispatched` -> ... -> `Completed`)
10. Ambulance released upon completion and performance recorded in `dispatch_logs`.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import json
import secrets
from typing import Any, Dict, Iterable, List, Optional

import pandas as pd

from database.schema import (
    EmergencyMission,
    assign_ambulance_transactional,
    confirm_mission_hospital_transactional,
    fetch_missions,
    get_session,
    init_database,
    update_mission_status_transactional,
)
from src.assessment.emergency_assessor import (
    EmergencyAssessment,
    assess_emergency,
    map_category_to_emergency_type,
)
from src.dispatch_optimization.allocator import AmbulanceCandidate, AmbulanceDispatcher
from src.hospital_recommendation.recommender import HospitalRecommendation, HospitalRecommender
from src.route_optimization.road_network import BengaluruRoadNetwork
from src.route_optimization.routing_engine import RankedRouteOption, RouteOptimizer
from src.utils.validators import VALID_ROLES, sanitize_text_field, validate_bengaluru_coordinates, validate_choice

ROLE_IDENTIFICATION_NOTICE = (
    "Public role identification ('Dispatcher' / 'Driver') is for demonstration purposes only "
    "and is NOT secure access control."
)


@dataclass
class IntegratedMissionPackage:
    """Complete result bundle from running the end-to-end dispatch workflow."""

    mission_id: str
    incident_id: str
    assessment: EmergencyAssessment
    ranked_ambulances: List[AmbulanceCandidate]
    assigned_ambulance: Optional[AmbulanceCandidate]
    top_three_routes: List[RankedRouteOption]
    recommended_hospitals: List[HospitalRecommendation]
    journey_status: str


def _normalize_role_label(role_label: str) -> str:
    return validate_choice(role_label or "Dispatcher", VALID_ROLES, "Role")


def _active_assigned_ambulance_ids(database_url: Optional[str] = None) -> set[str]:
    missions = fetch_missions(active_only=True, limit=200, database_url=database_url)
    return {str(m["assigned_ambulance_id"]) for m in missions if m.get("assigned_ambulance_id")}


def create_assessed_mission(
    dest_label: str,
    dest_lat: float,
    dest_lon: float,
    emergency_category: str,
    reported_symptoms: Optional[Iterable[str]] = None,
    consciousness_status: str = "Unknown",
    breathing_difficulty: str = "Unknown",
    visible_injuries: str = "Unknown",
    affected_people: str = "Unknown",
    reported_severity: str = "Unknown",
    notes: str = "",
    incident_id: Optional[str] = None,
    role_label: str = "Dispatcher",
    database_url: Optional[str] = None,
) -> tuple[str, str, EmergencyAssessment]:
    """Steps 1–3: Validate emergency inputs, run structured assessment, and record mission."""
    role = _normalize_role_label(role_label)
    v_lat, v_lon = validate_bengaluru_coordinates(dest_lat, dest_lon)
    clean_dest = sanitize_text_field(dest_label, "Destination label", max_length=120, allow_empty=False)
    clean_notes = sanitize_text_field(notes, "Notes", max_length=240)

    assessment = assess_emergency(
        emergency_category=emergency_category,
        reported_symptoms=reported_symptoms,
        consciousness_status=consciousness_status,
        breathing_difficulty=breathing_difficulty,
        visible_injuries=visible_injuries,
        affected_people=affected_people,
        reported_severity=reported_severity,
        notes=clean_notes,
    )

    mission_id = f"MSN_{secrets.token_hex(4).upper()}"
    inc_id = incident_id or f"INC_{secrets.token_hex(4).upper()}"
    now_iso = datetime.now(timezone.utc).isoformat()

    init_database(database_url)
    with get_session(database_url) as sess:
        sess.add(
            EmergencyMission(
                mission_id=mission_id,
                incident_id=inc_id,
                created_at=now_iso,
                updated_at=now_iso,
                created_by=f"{role} (Public Demo)",
                dest_label=clean_dest,
                dest_lat=v_lat,
                dest_lon=v_lon,
                emergency_category=assessment.emergency_category,
                mapped_emergency_type=assessment.mapped_emergency_type,
                priority=assessment.priority,
                urgency_tier=assessment.urgency_tier,
                consciousness_status=assessment.consciousness_status,
                breathing_difficulty=assessment.breathing_difficulty,
                visible_injuries=assessment.visible_injuries,
                affected_people=assessment.affected_people,
                reported_symptoms=json.dumps(assessment.reported_symptoms),
                assessment_rules=json.dumps(assessment.triggered_rules),
                journey_status="Reported",
                notes=clean_notes,
                is_simulation=True,
            )
        )
    return mission_id, inc_id, assessment


def dispatch_ambulance_to_mission(
    mission_id: str,
    network: BengaluruRoadNetwork,
    ambulances_df: pd.DataFrame,
    hospitals_df: pd.DataFrame,
    dest_lat: float,
    dest_lon: float,
    emergency_category: str,
    priority: int,
    database_url: Optional[str] = None,
) -> IntegratedMissionPackage:
    """Steps 4–9: Rank available ambulances (no double-assign), compute top-3 routes, recommend hospitals."""
    busy_ids = _active_assigned_ambulance_ids(database_url)
    engine_type = (
        emergency_category
        if emergency_category in {"Cardiac", "Trauma/RTA", "Stroke", "Respiratory", "Obstetric", "Burn", "General Medical"}
        else map_category_to_emergency_type(emergency_category)
    )

    dispatcher = AmbulanceDispatcher(network)
    ranked_ambs = dispatcher.rank_ambulances(
        dest_lat,
        dest_lon,
        engine_type,
        priority,
        ambulances_df,
        excluded_ambulance_ids=busy_ids,
        top_k=5,
    )

    hosp_rec = HospitalRecommender(network)
    top_hosps = hosp_rec.recommend(dest_lat, dest_lon, emergency_category, priority, hospitals_df, top_k=5)

    assigned = ranked_ambs[0] if ranked_ambs else None
    top_routes: List[RankedRouteOption] = []
    status = "Reported"

    if assigned is not None:
        router = RouteOptimizer(network)
        top_routes = router.recommend_top_three_routes(assigned.lat, assigned.lon, dest_lat, dest_lon)
        best_route = top_routes[0] if top_routes else None
        assign_ambulance_transactional(
            mission_id=mission_id,
            ambulance_id=assigned.ambulance_id,
            origin_label=f"{assigned.base_station} ({assigned.zone})",
            origin_lat=assigned.lat,
            origin_lon=assigned.lon,
            selected_route_mode=best_route.strategy_name if best_route else "Traffic-Aware Optimized",
            estimated_distance_km=best_route.distance_km if best_route else assigned.road_distance_km,
            estimated_travel_min=best_route.estimated_travel_time_min if best_route else assigned.estimated_travel_min,
            recommended_hospital_id=top_hosps[0].hospital_id if top_hosps else None,
            dispatch_score=assigned.composite_score_100,
            rationale=assigned.explanation,
            database_url=database_url,
        )
        status = "Dispatched"

    assessment = assess_emergency(emergency_category=emergency_category)
    return IntegratedMissionPackage(
        mission_id=mission_id,
        incident_id=mission_id,
        assessment=assessment,
        ranked_ambulances=ranked_ambs,
        assigned_ambulance=assigned,
        top_three_routes=top_routes,
        recommended_hospitals=top_hosps,
        journey_status=status,
    )


def execute_integrated_dispatch_workflow(
    network: BengaluruRoadNetwork,
    ambulances_df: pd.DataFrame,
    hospitals_df: pd.DataFrame,
    dest_label: str,
    dest_lat: float,
    dest_lon: float,
    emergency_category: str,
    reported_symptoms: Optional[Iterable[str]] = None,
    consciousness_status: str = "Unknown",
    breathing_difficulty: str = "Unknown",
    visible_injuries: str = "Unknown",
    affected_people: str = "Unknown",
    reported_severity: str = "Unknown",
    notes: str = "",
    role_label: str = "Dispatcher",
    database_url: Optional[str] = None,
) -> IntegratedMissionPackage:
    """Execute the full end-to-end dispatch workflow (report -> assess -> allocate -> route -> hospital)."""
    mission_id, inc_id, assessment = create_assessed_mission(
        dest_label=dest_label,
        dest_lat=dest_lat,
        dest_lon=dest_lon,
        emergency_category=emergency_category,
        reported_symptoms=reported_symptoms,
        consciousness_status=consciousness_status,
        breathing_difficulty=breathing_difficulty,
        visible_injuries=visible_injuries,
        affected_people=affected_people,
        reported_severity=reported_severity,
        notes=notes,
        role_label=role_label,
        database_url=database_url,
    )
    pkg = dispatch_ambulance_to_mission(
        mission_id=mission_id,
        network=network,
        ambulances_df=ambulances_df,
        hospitals_df=hospitals_df,
        dest_lat=dest_lat,
        dest_lon=dest_lon,
        emergency_category=assessment.emergency_category,
        priority=assessment.priority,
        database_url=database_url,
    )
    pkg.incident_id = inc_id
    pkg.assessment = assessment
    return pkg


def confirm_hospital_for_mission(
    mission_id: str,
    hospital_id: str,
    role_label: str = "Dispatcher",
    database_url: Optional[str] = None,
) -> Dict[str, Any]:
    """Step 10: Dispatcher confirms hospital destination in demo mode."""
    role = _normalize_role_label(role_label)
    return confirm_mission_hospital_transactional(
        mission_id=mission_id,
        hospital_id=hospital_id,
        confirmed_by=f"{role} (Public Demo)",
        database_url=database_url,
    )


def advance_mission_journey(
    mission_id: str,
    new_status: str,
    notes: Optional[str] = None,
    database_url: Optional[str] = None,
) -> Dict[str, Any]:
    """Step 11: Driver / Dispatcher updates mission journey status."""
    clean_notes = sanitize_text_field(notes, "Status note", max_length=240) if notes else None
    return update_mission_status_transactional(
        mission_id=mission_id,
        new_status=new_status,
        notes=clean_notes,
        database_url=database_url,
    )


def list_missions(
    active_only: bool = True,
    limit: int = 50,
    database_url: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """List emergency missions from SQLite."""
    return fetch_missions(active_only=active_only, limit=limit, database_url=database_url)
