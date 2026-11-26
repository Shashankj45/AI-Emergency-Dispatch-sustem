"""Intelligent multi-criteria ambulance dispatch and multi-incident allocation engine."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from configs.settings import DispatchWeights, get_settings
from src.route_optimization.road_network import BengaluruRoadNetwork
from src.route_optimization.routing_engine import RouteOptimizer, RouteResult
from src.utils.geo import haversine_km
from src.utils.logger import get_logger
from src.utils.validators import (
    VALID_EMERGENCY_TYPES,
    validate_bengaluru_coordinates,
    validate_choice,
    validate_priority,
)

logger = get_logger(__name__)

CAPABILITY_FIT = {
    # (priority, emergency_type_group) -> {unit_type: fit_score in [0, 1]}
    "cardiac_critical": {"Cardiac-ICU": 1.00, "ALS": 0.85, "BLS": 0.35},
    "high_acuity": {"Cardiac-ICU": 0.96, "ALS": 0.92, "BLS": 0.50},
    "standard": {"Cardiac-ICU": 0.85, "ALS": 0.90, "BLS": 0.88},
}


def _capability_score(unit_type: str, emergency_type: str, priority: int) -> float:
    if emergency_type in {"Cardiac", "Stroke"} and priority == 1:
        profile = CAPABILITY_FIT["cardiac_critical"]
    elif priority == 1 or emergency_type in {"Trauma/RTA", "Burn", "Respiratory"}:
        profile = CAPABILITY_FIT["high_acuity"]
    else:
        profile = CAPABILITY_FIT["standard"]
    return float(profile.get(unit_type, 0.70))


@dataclass
class AmbulanceCandidate:
    """Ranked ambulance candidate with transparent multi-criteria breakdown."""

    rank: int
    ambulance_id: str
    call_sign: str
    unit_type: str
    zone: str
    base_station: str
    lat: float
    lon: float
    straight_line_km: float
    road_distance_km: float
    estimated_travel_min: float
    route_avg_congestion: float
    capability_fit: float
    workload_penalty: float
    composite_cost: float
    composite_score_100: float
    route_result: RouteResult
    explanation: str
    is_geographically_closest: bool = False


@dataclass
class MultiIncidentAssignment:
    """Result of assigning multiple simultaneous incidents to unique ambulances."""

    incident_id: str
    emergency_type: str
    priority: int
    assigned_ambulance_id: Optional[str]
    call_sign: Optional[str]
    unit_type: Optional[str]
    estimated_travel_min: Optional[float]
    road_distance_km: Optional[float]
    composite_score_100: Optional[float]
    status: str  # "assigned" or "unserved"
    explanation: str


class AmbulanceDispatcher:
    """Traffic-aware, multi-criteria ambulance allocation engine."""

    def __init__(
        self,
        network: BengaluruRoadNetwork,
        weights: Optional[DispatchWeights] = None,
    ) -> None:
        self.network = network
        self.router = RouteOptimizer(network)
        self.weights = weights or get_settings().dispatch_weights

    def rank_ambulances(
        self,
        incident_lat: float,
        incident_lon: float,
        emergency_type: str,
        priority: int,
        ambulances_df: pd.DataFrame,
        excluded_ambulance_ids: Optional[Set[str]] = None,
        top_k: int = 5,
    ) -> List[AmbulanceCandidate]:
        """Evaluate and rank available ambulances for an incident."""
        lat, lon = validate_bengaluru_coordinates(incident_lat, incident_lon)
        etype = validate_choice(emergency_type, VALID_EMERGENCY_TYPES, "Emergency type")
        prio = validate_priority(priority)
        excluded = excluded_ambulance_ids or set()

        avail = ambulances_df[
            (ambulances_df["status"] == "available")
            & (~ambulances_df["ambulance_id"].isin(excluded))
        ].copy()

        if avail.empty:
            return []

        inc_node, inc_snap_km = self.network.snap_to_node(lat, lon)
        raw_rows = []
        min_geo_dist = float("inf")

        for row in avail.itertuples(index=False):
            a_lat, a_lon = float(row.lat), float(row.lon)
            geo_km = haversine_km(a_lat, a_lon, lat, lon)
            if geo_km < min_geo_dist:
                min_geo_dist = geo_km

            amb_node, amb_snap_km = self.network.snap_to_node(a_lat, a_lon)
            route = self.router.find_route(amb_node, inc_node, mode="traffic_aware", algorithm="astar")
            if not route.reachable:
                continue

            snap_min = ((amb_snap_km + inc_snap_km) / 18.0) * 60.0
            total_dist = round(route.total_distance_km + amb_snap_km + inc_snap_km, 3)
            total_time = round(route.estimated_time_min + snap_min, 2)
            route.total_distance_km = total_dist
            route.estimated_time_min = total_time

            cap_fit = _capability_score(str(row.unit_type), etype, prio)
            workload = min(1.0, (float(row.missions_completed_today) / 6.0) * 0.7 + (float(row.shift_hours_elapsed) / 12.0) * 0.3)

            raw_rows.append(
                {
                    "row": row,
                    "geo_km": round(geo_km, 3),
                    "road_km": total_dist,
                    "time_min": total_time,
                    "cong": route.avg_congestion,
                    "cap_fit": cap_fit,
                    "cap_penalty": 1.0 - cap_fit,
                    "workload": round(workload, 3),
                    "route": route,
                }
            )

        if not raw_rows:
            return []

        max_time = max(r["time_min"] for r in raw_rows) or 1.0
        max_dist = max(r["road_km"] for r in raw_rows) or 1.0
        w = self.weights

        candidates: List[AmbulanceCandidate] = []
        for item in raw_rows:
            row = item["row"]
            norm_time = item["time_min"] / max_time
            norm_dist = item["road_km"] / max_dist
            # Higher priority increases travel-time & capability urgency
            prio_boost = {1: 1.15, 2: 1.00, 3: 0.90}[prio]

            cost = (
                w.travel_time * norm_time * prio_boost
                + w.congestion_penalty * item["cong"]
                + w.capability_match * item["cap_penalty"] * prio_boost
                + w.distance * norm_dist
                + w.workload_balance * item["workload"]
            )
            score_100 = round(max(0.0, min(100.0, (1.0 - cost) * 100.0)), 1)
            is_closest = abs(item["geo_km"] - min_geo_dist) < 1e-3

            candidates.append(
                AmbulanceCandidate(
                    rank=0,
                    ambulance_id=str(row.ambulance_id),
                    call_sign=str(row.call_sign),
                    unit_type=str(row.unit_type),
                    zone=str(row.zone),
                    base_station=str(row.base_station),
                    lat=float(row.lat),
                    lon=float(row.lon),
                    straight_line_km=item["geo_km"],
                    road_distance_km=item["road_km"],
                    estimated_travel_min=item["time_min"],
                    route_avg_congestion=item["cong"],
                    capability_fit=item["cap_fit"],
                    workload_penalty=item["workload"],
                    composite_cost=round(cost, 4),
                    composite_score_100=score_100,
                    route_result=item["route"],
                    explanation="",
                    is_geographically_closest=is_closest,
                )
            )

        candidates.sort(key=lambda c: (c.composite_cost, c.estimated_travel_min))
        closest_cand = min(candidates, key=lambda c: c.straight_line_km)

        for idx, cand in enumerate(candidates, start=1):
            cand.rank = idx
            reasons = [
                f"ETA {cand.estimated_travel_min:.1f} min via {cand.road_distance_km:.2f} km road path",
                f"route congestion {cand.route_avg_congestion:.0%}",
                f"{cand.unit_type} clinical capability fit {cand.capability_fit:.0%} for P{prio} {etype}",
            ]
            if idx == 1 and not cand.is_geographically_closest and closest_cand.ambulance_id != cand.ambulance_id:
                reasons.append(
                    f"outperforms geographically closer {closest_cand.ambulance_id} "
                    f"({closest_cand.straight_line_km:.2f} km straight-line, "
                    f"ETA {closest_cand.estimated_travel_min:.1f} min, {closest_cand.unit_type}) "
                    f"on traffic-adjusted time and capability"
                )
            cand.explanation = "; ".join(reasons) + "."

        return candidates[:top_k]

    def allocate_multi_incident(
        self,
        incidents_df: pd.DataFrame,
        ambulances_df: pd.DataFrame,
    ) -> List[MultiIncidentAssignment]:
        """Optimally allocate unique ambulances across simultaneous incidents using Hungarian assignment."""
        if incidents_df.empty:
            return []

        avail = ambulances_df[ambulances_df["status"] == "available"].copy().reset_index(drop=True)
        # Order incidents by priority (1 first), then severity descending
        inc_sorted = incidents_df.sort_values(
            by=["priority", "severity_score"], ascending=[True, False]
        ).reset_index(drop=True)

        if avail.empty:
            return [
                MultiIncidentAssignment(
                    incident_id=str(r.incident_id),
                    emergency_type=str(r.emergency_type),
                    priority=int(r.priority),
                    assigned_ambulance_id=None,
                    call_sign=None,
                    unit_type=None,
                    estimated_travel_min=None,
                    road_distance_km=None,
                    composite_score_100=None,
                    status="unserved",
                    explanation="No available ambulances in fleet.",
                )
                for r in inc_sorted.itertuples(index=False)
            ]

        n_inc = len(inc_sorted)
        n_amb = len(avail)
        # If more incidents than ambulances, serve highest-priority first batch via optimal matching
        active_batch = inc_sorted.iloc[:n_amb].copy()
        overflow = inc_sorted.iloc[n_amb:].copy()

        cost_matrix = np.full((len(active_batch), n_amb), 1e4, dtype=float)
        cell_meta: Dict[Tuple[int, int], AmbulanceCandidate] = {}

        for i, inc in enumerate(active_batch.itertuples(index=False)):
            ranked = self.rank_ambulances(
                float(inc.lat),
                float(inc.lon),
                str(inc.emergency_type),
                int(inc.priority),
                avail,
                top_k=n_amb,
            )
            amb_lookup = {c.ambulance_id: c for c in ranked}
            prio_weight = {1: 1.5, 2: 1.15, 3: 1.0}[int(inc.priority)]
            for j, amb in enumerate(avail.itertuples(index=False)):
                cand = amb_lookup.get(str(amb.ambulance_id))
                if cand is not None:
                    cost_matrix[i, j] = cand.estimated_travel_min * prio_weight + (1.0 - cand.capability_fit) * 8.0
                    cell_meta[(i, j)] = cand

        row_ind, col_ind = linear_sum_assignment(cost_matrix)
        assigned_map: Dict[int, AmbulanceCandidate] = {}
        for r_i, c_j in zip(row_ind, col_ind):
            if cost_matrix[r_i, c_j] < 1e3 and (r_i, c_j) in cell_meta:
                assigned_map[r_i] = cell_meta[(r_i, c_j)]

        assignments: List[MultiIncidentAssignment] = []
        for i, inc in enumerate(active_batch.itertuples(index=False)):
            cand = assigned_map.get(i)
            if cand is None:
                assignments.append(
                    MultiIncidentAssignment(
                        incident_id=str(inc.incident_id),
                        emergency_type=str(inc.emergency_type),
                        priority=int(inc.priority),
                        assigned_ambulance_id=None,
                        call_sign=None,
                        unit_type=None,
                        estimated_travel_min=None,
                        road_distance_km=None,
                        composite_score_100=None,
                        status="unserved",
                        explanation="No reachable route under current network closures.",
                    )
                )
            else:
                assignments.append(
                    MultiIncidentAssignment(
                        incident_id=str(inc.incident_id),
                        emergency_type=str(inc.emergency_type),
                        priority=int(inc.priority),
                        assigned_ambulance_id=cand.ambulance_id,
                        call_sign=cand.call_sign,
                        unit_type=cand.unit_type,
                        estimated_travel_min=cand.estimated_travel_min,
                        road_distance_km=cand.road_distance_km,
                        composite_score_100=cand.composite_score_100,
                        status="assigned",
                        explanation=f"Globally matched (no double-assignment): {cand.explanation}",
                    )
                )

        for inc in overflow.itertuples(index=False):
            assignments.append(
                MultiIncidentAssignment(
                    incident_id=str(inc.incident_id),
                    emergency_type=str(inc.emergency_type),
                    priority=int(inc.priority),
                    assigned_ambulance_id=None,
                    call_sign=None,
                    unit_type=None,
                    estimated_travel_min=None,
                    road_distance_km=None,
                    composite_score_100=None,
                    status="unserved",
                    explanation="Queued/unserved: simultaneous incidents exceeded available fleet.",
                )
            )

        return assignments
