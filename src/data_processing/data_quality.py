"""Data cleaning, validation, outlier detection, and data quality reporting."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

from configs.settings import get_settings
from src.utils.geo import classify_bengaluru_zone
from src.utils.logger import get_logger

logger = get_logger(__name__)


@dataclass
class TableQualityMetrics:
    """Quality summary for a single cleaned dataset."""

    table_name: str
    raw_rows: int
    clean_rows: int
    duplicates_removed: int
    missing_values_imputed: int
    invalid_coords_removed: int
    outliers_clipped_or_flagged: int
    consistency_fixes: int
    notes: List[str] = field(default_factory=list)


def clean_and_validate_table(
    df: pd.DataFrame,
    table_name: str,
    id_column: str | None = None,
    has_coords: bool = False,
    numeric_bounds: Dict[str, Tuple[float, float]] | None = None,
) -> Tuple[pd.DataFrame, TableQualityMetrics]:
    """Run standardized cleaning, deduplication, coordinate validation, and IQR/range checks."""
    settings = get_settings()
    bounds = settings.bounds
    raw_rows = len(df)
    cleaned = df.copy()
    missing_imputed = 0
    invalid_coords = 0
    outliers_handled = 0
    consistency_fixes = 0

    # 1. Duplicate removal
    if id_column and id_column in cleaned.columns:
        before = len(cleaned)
        cleaned = cleaned.drop_duplicates(subset=[id_column], keep="first")
        dup_removed = before - len(cleaned)
    else:
        before = len(cleaned)
        cleaned = cleaned.drop_duplicates()
        dup_removed = before - len(cleaned)

    # 2. Missing value handling
    for col in cleaned.columns:
        na_count = int(cleaned[col].isna().sum())
        if na_count == 0:
            continue
        if col == "assigned_incident_id":
            continue  # Nullable by design for idle ambulances
        if pd.api.types.is_numeric_dtype(cleaned[col]):
            fill_val = float(cleaned[col].median()) if not cleaned[col].dropna().empty else 0.0
            cleaned[col] = cleaned[col].fillna(fill_val)
            missing_imputed += na_count
        else:
            mode_series = cleaned[col].dropna().mode()
            fill_str = str(mode_series.iloc[0]) if not mode_series.empty else "Unknown"
            cleaned[col] = cleaned[col].fillna(fill_str)
            missing_imputed += na_count

    # 3. Coordinate validation inside Bengaluru bounding box
    if has_coords and {"lat", "lon"}.issubset(cleaned.columns):
        cleaned["lat"] = pd.to_numeric(cleaned["lat"], errors="coerce")
        cleaned["lon"] = pd.to_numeric(cleaned["lon"], errors="coerce")
        valid_mask = (
            cleaned["lat"].between(bounds.lat_min, bounds.lat_max)
            & cleaned["lon"].between(bounds.lon_min, bounds.lon_max)
            & np.isfinite(cleaned["lat"])
            & np.isfinite(cleaned["lon"])
        )
        invalid_coords = int((~valid_mask).sum())
        cleaned = cleaned.loc[valid_mask].copy()

        # Zone consistency check
        if "zone" in cleaned.columns:
            expected_zones = [
                classify_bengaluru_zone(float(r.lat), float(r.lon))
                for r in cleaned.itertuples(index=False)
            ]
            mismatches = cleaned["zone"].astype(str) != pd.Series(expected_zones, index=cleaned.index)
            consistency_fixes += int(mismatches.sum())
            if mismatches.any():
                cleaned["zone"] = expected_zones

    # 4. Numerical range & outlier handling
    if numeric_bounds:
        for col, (lo, hi) in numeric_bounds.items():
            if col not in cleaned.columns:
                continue
            series = pd.to_numeric(cleaned[col], errors="coerce")
            out_mask = (series < lo) | (series > hi) | (~np.isfinite(series))
            count_out = int(out_mask.sum())
            if count_out > 0:
                outliers_handled += count_out
                cleaned[col] = series.clip(lower=lo, upper=hi).fillna((lo + hi) / 2.0)

    # 5. Domain-specific consistency checks
    if table_name == "hospitals":
        if {"total_er_beds", "simulated_available_er_beds"}.issubset(cleaned.columns):
            over = cleaned["simulated_available_er_beds"] > cleaned["total_er_beds"]
            if over.any():
                consistency_fixes += int(over.sum())
                cleaned.loc[over, "simulated_available_er_beds"] = cleaned.loc[over, "total_er_beds"]
        if {"total_icu_beds", "simulated_available_icu_beds"}.issubset(cleaned.columns):
            over_icu = cleaned["simulated_available_icu_beds"] > cleaned["total_icu_beds"]
            if over_icu.any():
                consistency_fixes += int(over_icu.sum())
                cleaned.loc[over_icu, "simulated_available_icu_beds"] = cleaned.loc[over_icu, "total_icu_beds"]

    if table_name == "traffic_observations":
        if {"observed_speed_kmph", "speed_limit_kmph"}.issubset(cleaned.columns):
            # Recompute travel_time_min if speed and length are present to ensure internal consistency
            if {"length_km", "travel_time_min"}.issubset(cleaned.columns):
                expected_tt = (cleaned["length_km"] / cleaned["observed_speed_kmph"].clip(lower=5.0)) * 60.0
                diff = (cleaned["travel_time_min"] - expected_tt).abs() > 0.2
                if diff.any():
                    consistency_fixes += int(diff.sum())
                    cleaned["travel_time_min"] = expected_tt.round(2)

    notes: List[str] = []
    if dup_removed:
        notes.append(f"Removed {dup_removed} duplicate rows.")
    if invalid_coords:
        notes.append(f"Dropped {invalid_coords} out-of-bounds Bengaluru coordinate rows.")
    if outliers_handled:
        notes.append(f"Clipped {outliers_handled} out-of-range numeric values.")

    metrics = TableQualityMetrics(
        table_name=table_name,
        raw_rows=raw_rows,
        clean_rows=len(cleaned),
        duplicates_removed=dup_removed,
        missing_values_imputed=missing_imputed,
        invalid_coords_removed=invalid_coords,
        outliers_clipped_or_flagged=outliers_handled,
        consistency_fixes=consistency_fixes,
        notes=notes,
    )
    return cleaned.reset_index(drop=True), metrics


def check_referential_integrity(datasets: Dict[str, pd.DataFrame]) -> Dict[str, Any]:
    """Verify foreign-key / node references across cleaned tables."""
    valid_nodes = set(datasets["road_nodes"]["node_id"].astype(str))
    edges = datasets["road_edges"]
    hospitals = datasets["hospitals"]
    ambulances = datasets["ambulances"]
    incidents = datasets["emergency_incidents"]

    orphan_edge_src = int((~edges["source_node"].isin(valid_nodes)).sum())
    orphan_edge_tgt = int((~edges["target_node"].isin(valid_nodes)).sum())
    orphan_hosp_nodes = int((~hospitals["nearest_node_id"].isin(valid_nodes)).sum())
    orphan_amb_nodes = int((~ambulances["nearest_node_id"].isin(valid_nodes)).sum())
    orphan_inc_nodes = int((~incidents["nearest_node_id"].isin(valid_nodes)).sum())

    return {
        "orphan_edge_source_nodes": orphan_edge_src,
        "orphan_edge_target_nodes": orphan_edge_tgt,
        "orphan_hospital_nodes": orphan_hosp_nodes,
        "orphan_ambulance_nodes": orphan_amb_nodes,
        "orphan_incident_nodes": orphan_inc_nodes,
        "all_references_valid": (
            orphan_edge_src
            + orphan_edge_tgt
            + orphan_hosp_nodes
            + orphan_amb_nodes
            + orphan_inc_nodes
        )
        == 0,
    }


def save_quality_report(
    metrics_list: List[TableQualityMetrics],
    integrity_report: Dict[str, Any],
    output_path: Path | None = None,
) -> Path:
    """Persist structured JSON data quality report."""
    settings = get_settings()
    target = output_path or (settings.reports_dir / "data_quality_report.json")
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "data_transparency_notice": (
            "Datasets are synthetic/simulated around Bengaluru anchor geography for research "
            "and simulation only. No live hospital or operational telemetry is claimed."
        ),
        "tables": [asdict(m) for m in metrics_list],
        "referential_integrity": integrity_report,
    }
    with target.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
    logger.info("Saved data quality report -> %s", target)
    return target
