"""Phase 5 tests: intelligent ambulance dispatch and hospital recommendation engines."""

from __future__ import annotations

from src.data_processing.etl_pipeline import load_processed_datasets
from src.dispatch_optimization.allocator import AmbulanceDispatcher
from src.hospital_recommendation.recommender import HospitalRecommender
from src.route_optimization.road_network import BengaluruRoadNetwork


def test_ambulance_ranking_and_no_double_assignment() -> None:
    ds = load_processed_datasets()
    net = BengaluruRoadNetwork(ds["road_nodes"], ds["road_edges"])
    net.apply_traffic_conditions(hour=18, weather_condition="Light Rain", traffic_multiplier=1.1)

    dispatcher = AmbulanceDispatcher(net)
    # Priority 1 Cardiac event near Koramangala / Silk Board
    ranked = dispatcher.rank_ambulances(
        incident_lat=12.9280,
        incident_lon=77.6220,
        emergency_type="Cardiac",
        priority=1,
        ambulances_df=ds["ambulances"],
        top_k=5,
    )
    assert len(ranked) == 5
    assert ranked[0].rank == 1
    assert ranked[0].composite_score_100 >= ranked[1].composite_score_100
    assert ranked[0].estimated_travel_min > 0
    assert len(ranked[0].explanation) > 15

    # Multi-incident global allocation: ensure unique ambulance IDs (no double assignment)
    multi_incidents = ds["emergency_incidents"].tail(8).copy()
    assignments = dispatcher.allocate_multi_incident(multi_incidents, ds["ambulances"])
    assert len(assignments) == 8
    assigned_ids = [a.assigned_ambulance_id for a in assignments if a.assigned_ambulance_id is not None]
    assert len(assigned_ids) == len(set(assigned_ids))
    assert len(assigned_ids) == 8


def test_multi_incident_handles_fleet_exhaustion() -> None:
    ds = load_processed_datasets()
    net = BengaluruRoadNetwork(ds["road_nodes"], ds["road_edges"])
    dispatcher = AmbulanceDispatcher(net)

    # Keep only 3 available ambulances while 6 incidents occur
    amb_subset = ds["ambulances"].copy()
    avail_mask = amb_subset["status"] == "available"
    avail_indices = amb_subset[avail_mask].index.tolist()
    amb_subset.loc[avail_indices[3:], "status"] = "on_mission"

    incidents = ds["emergency_incidents"].head(6).copy()
    assignments = dispatcher.allocate_multi_incident(incidents, amb_subset)
    assigned = [a for a in assignments if a.status == "assigned"]
    unserved = [a for a in assignments if a.status == "unserved"]
    assert len(assigned) == 3
    assert len(unserved) == 3


def test_hospital_recommendation_respects_capabilities_and_disclaimers() -> None:
    ds = load_processed_datasets()
    net = BengaluruRoadNetwork(ds["road_nodes"], ds["road_edges"])
    net.apply_traffic_conditions(hour=10, weather_condition="Clear")

    recommender = HospitalRecommender(net)
    recs = recommender.recommend(
        incident_lat=12.9250,
        incident_lon=77.5938,
        emergency_type="Cardiac",
        priority=1,
        hospitals_df=ds["hospitals"],
        top_k=5,
    )
    assert len(recs) == 5
    assert recs[0].rank == 1
    assert recs[0].simulated_available_er_beds > 0
    assert recs[0].capacity_source == "simulated_hospital_capacity"
    assert "SIMULATED" in recs[0].disclaimer
