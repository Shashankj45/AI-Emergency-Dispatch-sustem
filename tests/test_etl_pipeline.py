"""Phase 2 tests: synthetic data generation, data quality cleaning, and ETL persistence."""

from __future__ import annotations

import json
from pathlib import Path
import pandas as pd

from configs.settings import get_settings
from database.schema import query_table
from src.data_processing.data_quality import clean_and_validate_table
from src.data_processing.etl_pipeline import load_processed_datasets, run_etl_pipeline


def test_clean_and_validate_handles_dirty_rows() -> None:
    dirty = pd.DataFrame(
        [
            {"incident_id": "I1", "lat": 12.9716, "lon": 77.5946, "zone": "East", "priority": 1, "severity_score": 0.9},
            {"incident_id": "I1", "lat": 12.9716, "lon": 77.5946, "zone": "East", "priority": 1, "severity_score": 0.9},  # duplicate
            {"incident_id": "I2", "lat": 28.6000, "lon": 77.2000, "zone": "North", "priority": 2, "severity_score": 0.5},  # out of Bengaluru bounds
            {"incident_id": "I3", "lat": 12.9352, "lon": 77.6245, "zone": "South", "priority": 9, "severity_score": None},  # bad priority + missing
        ]
    )
    cleaned, metrics = clean_and_validate_table(
        dirty,
        table_name="emergency_incidents",
        id_column="incident_id",
        has_coords=True,
        numeric_bounds={"priority": (1, 3), "severity_score": (0.05, 1.0)},
    )
    assert metrics.duplicates_removed == 1
    assert metrics.invalid_coords_removed == 1
    assert metrics.missing_values_imputed == 1
    assert metrics.outliers_clipped_or_flagged >= 1
    assert len(cleaned) == 2
    assert cleaned.loc[cleaned["incident_id"] == "I1", "zone"].iloc[0] == "Central"
    assert cleaned.loc[cleaned["incident_id"] == "I3", "priority"].iloc[0] == 3


def test_etl_pipeline_end_to_end(tmp_path: Path) -> None:
    db_url = f"sqlite:///{(tmp_path / 'etl_test.db').as_posix()}"
    datasets, metrics = run_etl_pipeline(force_regenerate=True, database_url=db_url)

    assert len(datasets) == 8
    assert len(datasets["road_nodes"]) >= 120
    assert len(datasets["road_edges"]) >= 150
    assert len(datasets["hospitals"]) == 20
    assert len(datasets["ambulances"]) == 32
    assert len(datasets["traffic_observations"]) == 26000
    assert len(datasets["historical_demand"]) == 90 * 24 * 5
    assert len(datasets["emergency_incidents"]) == 450

    # Verify all 5 Bengaluru zones exist in nodes, ambulances, incidents
    for table in ("road_nodes", "ambulances", "emergency_incidents", "hospitals"):
        assert set(datasets[table]["zone"].unique()) == {"Central", "East", "North", "South", "West"}

    # Verify DB persistence via parameterized query
    db_hospitals = query_table("hospitals", zone="East", database_url=db_url)
    assert not db_hospitals.empty
    assert (db_hospitals["capacity_source"] == "simulated_hospital_capacity").all()

    # Verify quality report created
    report_path = get_settings().reports_dir / "data_quality_report.json"
    assert report_path.exists()
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["referential_integrity"]["all_references_valid"] is True

    # Verify load_processed_datasets works
    loaded = load_processed_datasets(auto_build=False)
    assert set(loaded.keys()) == set(datasets.keys())
