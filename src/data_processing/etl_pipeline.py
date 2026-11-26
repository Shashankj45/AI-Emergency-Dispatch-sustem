"""Reusable ETL pipeline for ingesting, cleaning, storing, and loading Bengaluru mobility data."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple

import pandas as pd

from configs.settings import get_settings
from database.schema import init_database, upsert_dataframe
from src.data_ingestion.bengaluru_data_generator import generate_all_datasets
from src.data_processing.data_quality import (
    TableQualityMetrics,
    check_referential_integrity,
    clean_and_validate_table,
    save_quality_report,
)
from src.utils.logger import get_logger

logger = get_logger(__name__)

TABLE_CLEANING_RULES = {
    "road_nodes": {
        "id_column": "node_id",
        "has_coords": True,
        "numeric_bounds": {"lat": (12.80, 13.16), "lon": (77.44, 77.79)},
    },
    "road_edges": {
        "id_column": "edge_id",
        "has_coords": False,
        "numeric_bounds": {
            "length_km": (0.05, 35.0),
            "lanes": (1, 10),
            "speed_limit_kmph": (10.0, 100.0),
            "base_congestion": (0.05, 0.99),
        },
    },
    "hospitals": {
        "id_column": "hospital_id",
        "has_coords": True,
        "numeric_bounds": {
            "trauma_level": (1, 3),
            "total_er_beds": (1, 500),
            "simulated_available_er_beds": (0, 500),
            "total_icu_beds": (0, 500),
            "simulated_available_icu_beds": (0, 500),
        },
    },
    "ambulances": {
        "id_column": "ambulance_id",
        "has_coords": True,
        "numeric_bounds": {
            "shift_hours_elapsed": (0.0, 24.0),
            "missions_completed_today": (0, 50),
            "equipment_score": (0.1, 1.0),
        },
    },
    "weather_conditions": {
        "id_column": "timestamp",
        "has_coords": False,
        "numeric_bounds": {
            "hour": (0, 23),
            "day_of_week": (0, 6),
            "temperature_c": (10.0, 45.0),
            "precipitation_mm": (0.0, 250.0),
            "visibility_km": (0.1, 30.0),
        },
    },
    "traffic_observations": {
        "id_column": "observation_id",
        "has_coords": False,
        "numeric_bounds": {
            "length_km": (0.05, 35.0),
            "lanes": (1, 10),
            "speed_limit_kmph": (10.0, 100.0),
            "base_congestion": (0.05, 0.99),
            "hour": (0, 23),
            "day_of_week": (0, 6),
            "congestion_level": (0.01, 0.99),
            "observed_speed_kmph": (3.0, 100.0),
            "travel_time_min": (0.1, 240.0),
        },
    },
    "historical_demand": {
        "id_column": None,
        "has_coords": False,
        "numeric_bounds": {
            "hour": (0, 23),
            "day_of_week": (0, 6),
            "precipitation_mm": (0.0, 250.0),
            "incident_count": (0, 200),
        },
    },
    "emergency_incidents": {
        "id_column": "incident_id",
        "has_coords": True,
        "numeric_bounds": {
            "priority": (1, 3),
            "severity_score": (0.05, 1.0),
        },
    },
}

DB_PERSISTED_TABLES = (
    "road_nodes",
    "road_edges",
    "hospitals",
    "ambulances",
    "emergency_incidents",
)


def run_etl_pipeline(
    force_regenerate: bool = False,
    database_url: str | None = None,
) -> Tuple[Dict[str, pd.DataFrame], List[TableQualityMetrics]]:
    """Execute end-to-end ETL: ingest -> clean & validate -> store processed files & SQLite DB."""
    settings = get_settings()
    synthetic_dir = settings.data_dir / "synthetic"
    processed_dir = settings.data_dir / "processed"
    processed_dir.mkdir(parents=True, exist_ok=True)

    expected_files = [synthetic_dir / f"{name}.csv" for name in TABLE_CLEANING_RULES]
    if force_regenerate or not all(p.exists() for p in expected_files):
        raw_datasets = generate_all_datasets(output_dir=synthetic_dir)
    else:
        raw_datasets = {
            name: pd.read_csv(synthetic_dir / f"{name}.csv")
            for name in TABLE_CLEANING_RULES
        }

    cleaned_datasets: Dict[str, pd.DataFrame] = {}
    quality_metrics: List[TableQualityMetrics] = []

    for name, rules in TABLE_CLEANING_RULES.items():
        cleaned_df, metrics = clean_and_validate_table(
            raw_datasets[name],
            table_name=name,
            id_column=rules["id_column"],  # type: ignore[arg-type]
            has_coords=bool(rules["has_coords"]),
            numeric_bounds=rules["numeric_bounds"],  # type: ignore[arg-type]
        )
        cleaned_datasets[name] = cleaned_df
        quality_metrics.append(metrics)

        # Save cleaned processed parquet + csv for fast analytics loading
        cleaned_df.to_parquet(processed_dir / f"{name}.parquet", index=False)
        cleaned_df.to_csv(processed_dir / f"{name}.csv", index=False)

    integrity = check_referential_integrity(cleaned_datasets)
    save_quality_report(quality_metrics, integrity)

    init_database(database_url)
    for table_name in DB_PERSISTED_TABLES:
        upsert_dataframe(cleaned_datasets[table_name], table_name, database_url=database_url)

    logger.info("ETL pipeline completed successfully across %d datasets.", len(cleaned_datasets))
    return cleaned_datasets, quality_metrics


def load_processed_datasets(auto_build: bool = True) -> Dict[str, pd.DataFrame]:
    """Load processed datasets from disk, running ETL automatically if missing."""
    settings = get_settings()
    processed_dir = settings.data_dir / "processed"
    parquet_paths = {name: processed_dir / f"{name}.parquet" for name in TABLE_CLEANING_RULES}

    if not all(p.exists() for p in parquet_paths.values()):
        if not auto_build:
            raise FileNotFoundError("Processed datasets not found. Run ETL pipeline first.")
        datasets, _ = run_etl_pipeline(force_regenerate=False)
        return datasets

    return {name: pd.read_parquet(path) for name, path in parquet_paths.items()}
