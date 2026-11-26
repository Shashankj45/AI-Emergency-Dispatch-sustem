"""Phase 6 tests: scenario simulation engine and optional grounded explainer."""

from __future__ import annotations

from src.data_processing.etl_pipeline import load_processed_datasets
from src.evaluation.ollama_explainer import generate_grounded_explanation
from src.route_optimization.road_network import BengaluruRoadNetwork
from src.simulation.scenario_engine import ScenarioConfig, ScenarioSimulator


def test_scenario_simulation_baseline_vs_optimized() -> None:
    ds = load_processed_datasets()
    net = BengaluruRoadNetwork(ds["road_nodes"], ds["road_edges"])
    sim = ScenarioSimulator(net, ds["ambulances"], ds["hospitals"], ds["emergency_incidents"])

    cfg = ScenarioConfig(
        name="Peak Monsoon Test",
        num_incidents=15,
        hour=18,
        weather_condition="Heavy Rain",
        traffic_multiplier=1.25,
        fleet_availability_pct=80.0,
        fleet_distribution="current",
        hospital_capacity_factor=0.8,
        random_seed=42,
    )
    summary = sim.run(cfg)

    assert summary.is_simulation is True
    assert "SIMULATION RESULTS ONLY" in summary.disclaimer
    assert summary.num_incidents == 15
    assert len(summary.per_incident_df) == 15
    assert summary.optimized_avg_response_min > 0
    assert summary.baseline_avg_response_min > 0
    # Optimized routing + global matching should yield lower or equal average response time
    assert summary.optimized_avg_response_min <= summary.baseline_avg_response_min + 0.25

    # Ensure zero duplicate ambulance assignments in optimized column
    opt_ambs = summary.per_incident_df["optimized_ambulance"].dropna().tolist()
    assert len(opt_ambs) == len(set(opt_ambs))


def test_simulation_road_closures_and_low_fleet() -> None:
    ds = load_processed_datasets()
    net = BengaluruRoadNetwork(ds["road_nodes"], ds["road_edges"])
    sim = ScenarioSimulator(net, ds["ambulances"], ds["hospitals"], ds["emergency_incidents"])

    closed = ds["road_edges"]["edge_id"].head(4).tolist()
    cfg = ScenarioConfig(
        name="Low Fleet + Closures",
        num_incidents=12,
        hour=9,
        weather_condition="Clear",
        traffic_multiplier=1.0,
        fleet_availability_pct=25.0,  # ~8 ambulances for 12 incidents -> unserved expected
        fleet_distribution="demand_balanced",
        closed_edge_ids=closed,
        random_seed=99,
    )
    summary = sim.run(cfg)
    assert summary.optimized_unserved >= 3
    assert summary.ambulance_utilization_pct <= 100.0


def test_deterministic_explainer_fallback() -> None:
    res = generate_grounded_explanation(
        "simulation",
        {
            "scenario_name": "Test",
            "num_incidents": 10,
            "optimized_avg_response_min": 8.4,
            "baseline_avg_response_min": 10.2,
            "avg_time_saved_min": 1.8,
            "pct_time_reduction": 17.6,
        },
    )
    assert res["source"] == "deterministic_engine"
    assert "Test" in res["explanation"]
    assert "simulated" in res["explanation"].lower()
