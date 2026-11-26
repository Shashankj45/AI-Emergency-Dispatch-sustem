"""Tests for Emergency Assessment, Top-3 Routing, Hospital Service Matching, Workflow & Public Role Identification."""

from __future__ import annotations

from pathlib import Path
import networkx as nx
import pandas as pd
import pytest

from database.schema import assign_ambulance_transactional, init_database
from src.assessment.emergency_assessor import ASSESSMENT_CATEGORIES, assess_emergency
from src.data_processing.etl_pipeline import load_processed_datasets
from src.hospital_recommendation.recommender import HospitalRecommender
from src.route_optimization.road_network import BengaluruRoadNetwork
from src.route_optimization.routing_engine import RouteOptimizer
from src.utils.validators import ValidationError
from src.workflow.emergency_workflow import (
    advance_mission_journey,
    confirm_hospital_for_mission,
    create_assessed_mission,
    execute_integrated_dispatch_workflow,
    list_missions,
)


def test_emergency_assessment_all_categories_and_missing_info() -> None:
    # Missing/Unknown info must NEVER delay dispatch
    res_unknown = assess_emergency(emergency_category="Other medical emergency")
    assert res_unknown.dispatch_ready is True
    assert res_unknown.priority == 3
    assert len(res_unknown.missing_or_unknown_fields) == 5
    assert "does NOT diagnose" in res_unknown.disclaimer

    # Cardiac or Unresponsive escalates transparently to Priority 1
    res_cardiac = assess_emergency(
        emergency_category="Cardiac emergency",
        consciousness_status="Unresponsive",
        breathing_difficulty="Severe Difficulty / Not Breathing",
    )
    assert res_cardiac.is_time_critical is True
    assert res_cardiac.priority == 1
    assert res_cardiac.mapped_emergency_type == "Cardiac"
    assert "Cardiac care" in res_cardiac.required_hospital_services
    assert len(res_cardiac.triggered_rules) >= 3

    for cat in ASSESSMENT_CATEGORIES:
        out = assess_emergency(emergency_category=cat)
        assert out.dispatch_ready is True
        assert out.required_hospital_services


def test_top_three_routes_and_no_invented_alternatives() -> None:
    ds = load_processed_datasets()
    net = BengaluruRoadNetwork(ds["road_nodes"], ds["road_edges"])
    router = RouteOptimizer(net)

    routes = router.recommend_top_three_routes(12.9784, 77.6408, 12.9352, 77.6245)
    assert 1 <= len(routes) <= 3
    # Ranked strictly non-decreasing by estimated travel time
    times = [r.estimated_travel_time_min for r in routes]
    assert times == sorted(times)
    # Distinct valid paths only (no duplicates)
    path_tuples = [tuple(r.path_nodes) for r in routes]
    assert len(path_tuples) == len(set(path_tuples))

    # Build a synthetic 3-node single-path graph to verify we do NOT invent 3 routes when only 1 exists
    tiny_nodes = pd.DataFrame(
        [
            {"node_id": "A", "name": "Node A", "zone": "Central", "lat": 12.97, "lon": 77.59, "is_major_junction": True},
            {"node_id": "B", "name": "Node B", "zone": "Central", "lat": 12.96, "lon": 77.60, "is_major_junction": True},
        ]
    )
    tiny_edges = pd.DataFrame(
        [
            {
                "edge_id": "E1",
                "source_node": "A",
                "target_node": "B",
                "road_name": "Only Link",
                "road_type": "arterial",
                "lanes": 4,
                "speed_limit_kmph": 40.0,
                "length_km": 2.0,
                "base_congestion": 0.4,
                "zone": "Central",
            }
        ]
    )
    tiny_net = BengaluruRoadNetwork(tiny_nodes, tiny_edges)
    tiny_router = RouteOptimizer(tiny_net)
    tiny_routes = tiny_router.recommend_top_three_routes(12.97, 77.59, 12.96, 77.60)
    assert len(tiny_routes) == 1

    # Out-of-bounds coordinates rejected
    with pytest.raises(ValidationError):
        router.recommend_top_three_routes(28.6139, 77.2090, 12.96, 77.60)


def test_hospital_matching_with_assessment_categories() -> None:
    ds = load_processed_datasets()
    net = BengaluruRoadNetwork(ds["road_nodes"], ds["road_edges"])
    rec = HospitalRecommender(net)

    cardiac_hosps = rec.recommend(12.9352, 77.6245, "Cardiac emergency", 1, ds["hospitals"], top_k=3)
    assert cardiac_hosps
    assert cardiac_hosps[0].address
    assert "Cardiac Care" in cardiac_hosps[0].relevant_services or cardiac_hosps[0].trauma_level <= 2
    assert "SIMULATED" in cardiac_hosps[0].disclaimer


def test_integrated_workflow_and_duplicate_assignment_prevention(tmp_path: Path) -> None:
    ds = load_processed_datasets()
    net = BengaluruRoadNetwork(ds["road_nodes"], ds["road_edges"])
    db_url = f"sqlite:///{(tmp_path / 'workflow_test.db').as_posix()}"
    init_database(db_url)

    pkg = execute_integrated_dispatch_workflow(
        network=net,
        ambulances_df=ds["ambulances"],
        hospitals_df=ds["hospitals"],
        dest_label="Koramangala Sony Signal",
        dest_lat=12.9352,
        dest_lon=77.6245,
        emergency_category="Road accident",
        consciousness_status="Drowsy / Confused",
        role_label="Dispatcher",
        database_url=db_url,
    )
    assert pkg.assigned_ambulance is not None
    assert pkg.journey_status == "Dispatched"
    assert 1 <= len(pkg.top_three_routes) <= 3
    assert pkg.recommended_hospitals

    # Attempting transactional assignment of the same active ambulance to another mission must fail
    m2_id, _, _ = create_assessed_mission(
        dest_label="Indiranagar 100ft Rd",
        dest_lat=12.9784,
        dest_lon=77.6408,
        emergency_category="Cardiac emergency",
        role_label="Dispatcher",
        database_url=db_url,
    )
    with pytest.raises(ValueError, match="Duplicate assignment blocked"):
        assign_ambulance_transactional(
            mission_id=m2_id,
            ambulance_id=pkg.assigned_ambulance.ambulance_id,
            origin_label="Test",
            origin_lat=12.97,
            origin_lon=77.59,
            selected_route_mode="Traffic-Aware Optimized",
            estimated_distance_km=5.0,
            estimated_travel_min=10.0,
            database_url=db_url,
        )

    # Confirm hospital & complete mission -> ambulance released
    conf = confirm_hospital_for_mission(
        pkg.mission_id, pkg.recommended_hospitals[0].hospital_id, role_label="Dispatcher", database_url=db_url
    )
    assert conf["hospital_confirmed"] is True

    advance_mission_journey(pkg.mission_id, "En Route to Scene", database_url=db_url)
    advance_mission_journey(pkg.mission_id, "Completed", notes="Patient handed over", database_url=db_url)

    active_after = list_missions(active_only=True, database_url=db_url)
    assert all(m["mission_id"] != pkg.mission_id for m in active_after)
