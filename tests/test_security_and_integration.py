"""Phase 8 tests: security invariants, SQL injection safety, and end-to-end integration."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import re

import pytest

from database.schema import DispatchLog, fetch_dispatch_logs, get_session, init_database, query_table
from src.data_processing.etl_pipeline import load_processed_datasets
from src.dispatch_optimization.allocator import AmbulanceDispatcher
from src.hospital_recommendation.recommender import HospitalRecommender
from src.route_optimization.road_network import BengaluruRoadNetwork
from src.traffic_prediction.trainer import TrafficPredictor
from src.utils.validators import ValidationError


def test_sql_injection_blocked_by_parameterization(tmp_path: Path) -> None:
    ds = load_processed_datasets()
    db_url = f"sqlite:///{(tmp_path / 'sec_test.db').as_posix()}"
    init_database(db_url)
    from database.schema import upsert_dataframe

    upsert_dataframe(ds["hospitals"], "hospitals", database_url=db_url)

    # Attempt SQL injection via zone filter
    injected = query_table("hospitals", zone="East' OR '1'='1", database_url=db_url)
    assert injected.empty

    # Verify table intact
    all_rows = query_table("hospitals", database_url=db_url)
    assert len(all_rows) == 20


def test_engines_reject_malformed_inputs() -> None:
    ds = load_processed_datasets()
    net = BengaluruRoadNetwork(ds["road_nodes"], ds["road_edges"])
    dispatcher = AmbulanceDispatcher(net)
    recommender = HospitalRecommender(net)

    with pytest.raises(ValidationError):
        dispatcher.rank_ambulances(51.5074, -0.1278, "Cardiac", 1, ds["ambulances"])  # London coords

    with pytest.raises(ValidationError):
        dispatcher.rank_ambulances(12.9716, 77.5946, "InvalidType", 1, ds["ambulances"])

    with pytest.raises(ValidationError):
        recommender.recommend(12.9716, 77.5946, "Cardiac", 99, ds["hospitals"])


def test_no_unsafe_code_execution_or_hardcoded_secrets() -> None:
    root = Path(__file__).resolve().parent.parent
    code_dirs = [root / "app.py", *(root / "src").rglob("*.py"), *(root / "pages").rglob("*.py"), *(root / "database").rglob("*.py")]
    forbidden_patterns = [
        re.compile(r"\beval\s*\("),
        re.compile(r"\bexec\s*\("),
        re.compile(r"shell\s*=\s*True"),
        re.compile(r"(api_key|secret_key|password)\s*=\s*['\"][^'\"]+['\"]", re.IGNORECASE),
    ]
    for path in code_dirs:
        content = path.read_text(encoding="utf-8")
        for pat in forbidden_patterns:
            assert pat.search(content) is None, f"Forbidden pattern {pat.pattern} found in {path}"


def test_full_end_to_end_pipeline_with_db_logging(tmp_path: Path) -> None:
    ds = load_processed_datasets()
    net = BengaluruRoadNetwork(ds["road_nodes"], ds["road_edges"])
    predictor = TrafficPredictor()
    edge_preds = predictor.predict_edges(ds["road_edges"], hour=19, day_of_week=4, weather_condition="Light Rain")
    net.apply_traffic_conditions(
        hour=19,
        weather_condition="Light Rain",
        edge_congestion_predictions=dict(zip(edge_preds["edge_id"], edge_preds["predicted_congestion"])),
    )

    dispatcher = AmbulanceDispatcher(net)
    recommender = HospitalRecommender(net)
    ranked = dispatcher.rank_ambulances(12.9591, 77.6974, "Trauma/RTA", 1, ds["ambulances"])
    hosps = recommender.recommend(12.9591, 77.6974, "Trauma/RTA", 1, ds["hospitals"])
    assert ranked and hosps

    db_url = f"sqlite:///{(tmp_path / 'integration.db').as_posix()}"
    init_database(db_url)
    with get_session(db_url) as sess:
        sess.add(
            DispatchLog(
                created_at=datetime.now(timezone.utc).isoformat(),
                incident_id="INT_001",
                ambulance_id=ranked[0].ambulance_id,
                hospital_id=hosps[0].hospital_id,
                estimated_travel_min=ranked[0].estimated_travel_min,
                estimated_distance_km=ranked[0].road_distance_km,
                dispatch_score=ranked[0].composite_score_100,
                rationale=ranked[0].explanation,
                is_simulation=True,
            )
        )
    logs = fetch_dispatch_logs(limit=5, database_url=db_url)
    assert len(logs) == 1
    assert logs[0]["incident_id"] == "INT_001"
