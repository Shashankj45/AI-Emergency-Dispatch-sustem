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

    route_res = generate_grounded_explanation(
        "route",
        {
            "strategy_name": "Traffic-Aware Optimized (A*)",
            "algorithm": "A*",
            "distance_km": 4.2,
            "estimated_travel_time_min": 9.5,
            "congestion_label": "Moderate",
            "traffic_congestion_pct": 42.0,
            "comparison_note": "Faster than shortest route.",
        },
    )
    assert route_res["source"] == "deterministic_engine"
    assert "4.2 km" in route_res["explanation"]


def test_ollama_explainer_live_mock_and_unreachable_fallback(monkeypatch) -> None:
    from types import SimpleNamespace
    import requests
    from configs.settings import get_settings

    mock_settings = SimpleNamespace(
        ollama_enabled=True,
        ollama_base_url="http://localhost:11434",
        ollama_model="llama3.2",
        ollama_timeout_seconds=5,
    )
    monkeypatch.setattr("src.evaluation.ollama_explainer.get_settings", lambda: mock_settings)

    class _OkResp:
        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict:
            return {"response": "- Unit AMB_01 selected based on 7.5 min ETA (simulated data)."}

    monkeypatch.setattr(requests, "post", lambda *a, **kw: _OkResp())
    live_res = generate_grounded_explanation("dispatch", {"ambulance_id": "AMB_01", "estimated_travel_min": 7.5})
    assert live_res["source"] == "ollama:llama3.2"
    assert "AMB_01" in live_res["explanation"]

    def _raise_conn(*args, **kwargs):
        raise requests.ConnectionError("Connection refused")

    monkeypatch.setattr(requests, "post", _raise_conn)
    fb_res = generate_grounded_explanation("dispatch", {"ambulance_id": "AMB_01", "estimated_travel_min": 7.5})
    assert fb_res["source"] == "deterministic_engine_fallback"
    assert "AMB_01" in fb_res["explanation"]
    get_settings.cache_clear()
