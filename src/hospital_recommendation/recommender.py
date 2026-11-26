"""Multi-criteria hospital recommendation engine with transparent capacity disclaimers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

import pandas as pd

from configs.settings import HospitalWeights, get_settings
from src.assessment.emergency_assessor import map_category_to_emergency_type
from src.route_optimization.road_network import BengaluruRoadNetwork
from src.route_optimization.routing_engine import RouteOptimizer, RouteResult
from src.utils.geo import haversine_km
from src.utils.validators import (
    VALID_ASSESSMENT_CATEGORIES,
    VALID_EMERGENCY_TYPES,
    validate_bengaluru_coordinates,
    validate_choice,
    validate_priority,
)


@dataclass
class HospitalRecommendation:
    """Ranked hospital recommendation with simulated capacity disclaimer."""

    rank: int
    hospital_id: str
    name: str
    zone: str
    area: str
    hospital_type: str
    trauma_level: int
    lat: float
    lon: float
    straight_line_km: float
    road_distance_km: float
    estimated_travel_min: float
    capability_match_score: float
    simulated_capacity_score: float
    simulated_available_er_beds: int
    simulated_available_icu_beds: int
    capacity_source: str
    composite_score_100: float
    route_result: RouteResult
    explanation: str
    disclaimer: str
    address: str = ""
    relevant_services: tuple[str, ...] = ()
    confirmation_required_notice: str = (
        "Hospital selection must be confirmed by authorized dispatch or medical control personnel."
    )


class HospitalRecommender:
    """Ranks Bengaluru hospitals by traffic-aware travel time, clinical capability, and simulated capacity."""

    CLINICAL_DISCLAIMER = (
        "Decision-support simulation only. Hospital bed/ICU counts are SIMULATED "
        "and not live telemetry; verify hospital readiness via medical control before transport."
    )

    def __init__(
        self,
        network: BengaluruRoadNetwork,
        weights: Optional[HospitalWeights] = None,
    ) -> None:
        self.network = network
        self.router = RouteOptimizer(network)
        self.weights = weights or get_settings().hospital_weights

    @staticmethod
    def _capability_match(row: object, emergency_type: str, priority: int) -> float:
        trauma_lvl = int(getattr(row, "trauma_level"))
        base = 1.0 if trauma_lvl == 1 else (0.80 if trauma_lvl == 2 else 0.60)
        if emergency_type == "Cardiac":
            spec = 1.0 if bool(getattr(row, "has_cardiac")) else 0.25
        elif emergency_type == "Stroke":
            spec = 1.0 if bool(getattr(row, "has_stroke")) else 0.25
        elif emergency_type == "Burn":
            spec = 1.0 if bool(getattr(row, "has_burn")) else 0.40
        elif emergency_type == "Obstetric":
            spec = 1.0 if bool(getattr(row, "has_maternity")) else 0.30
        elif emergency_type == "Trauma/RTA":
            spec = 1.0 if trauma_lvl == 1 else 0.65
        else:
            spec = 0.85

        if priority == 1 and trauma_lvl > 1 and emergency_type in {"Cardiac", "Stroke", "Trauma/RTA"}:
            base *= 0.90
        return round(0.4 * base + 0.6 * spec, 3)

    def recommend(
        self,
        incident_lat: float,
        incident_lon: float,
        emergency_type: str,
        priority: int,
        hospitals_df: pd.DataFrame,
        require_er_bed: bool = True,
        top_k: int = 5,
    ) -> List[HospitalRecommendation]:
        """Return top-k ranked hospitals for transporting a patient from the incident location."""
        lat, lon = validate_bengaluru_coordinates(incident_lat, incident_lon)
        allowed_types = VALID_EMERGENCY_TYPES | VALID_ASSESSMENT_CATEGORIES
        raw_etype = validate_choice(emergency_type, allowed_types, "Emergency type")
        etype = map_category_to_emergency_type(raw_etype)
        prio = validate_priority(priority)

        inc_node, inc_snap_km = self.network.snap_to_node(lat, lon)
        candidates = []

        for row in hospitals_df.itertuples(index=False):
            er_avail = int(row.simulated_available_er_beds)
            icu_avail = int(row.simulated_available_icu_beds)
            if require_er_bed and er_avail <= 0:
                continue

            h_lat, h_lon = float(row.lat), float(row.lon)
            h_node, h_snap_km = self.network.snap_to_node(h_lat, h_lon)
            route = self.router.find_route(inc_node, h_node, mode="traffic_aware", algorithm="astar")
            if not route.reachable:
                continue

            snap_min = ((inc_snap_km + h_snap_km) / 18.0) * 60.0
            road_km = round(route.total_distance_km + inc_snap_km + h_snap_km, 3)
            travel_min = round(route.estimated_time_min + snap_min, 2)
            route.total_distance_km = road_km
            route.estimated_time_min = travel_min

            cap_match = self._capability_match(row, etype, prio)
            er_ratio = min(1.0, er_avail / 8.0)
            icu_ratio = min(1.0, icu_avail / 5.0)
            sim_cap_score = round(0.5 * er_ratio + 0.5 * icu_ratio if prio == 1 else 0.75 * er_ratio + 0.25 * icu_ratio, 3)

            candidates.append(
                {
                    "row": row,
                    "geo_km": round(haversine_km(lat, lon, h_lat, h_lon), 3),
                    "road_km": road_km,
                    "travel_min": travel_min,
                    "cap_match": cap_match,
                    "sim_cap": sim_cap_score,
                    "route": route,
                }
            )

        if not candidates:
            return []

        max_time = max(c["travel_min"] for c in candidates) or 1.0
        max_dist = max(c["road_km"] for c in candidates) or 1.0
        w = self.weights

        recs: List[HospitalRecommendation] = []
        for item in candidates:
            row = item["row"]
            cost = (
                w.travel_time * (item["travel_min"] / max_time)
                + w.capability_match * (1.0 - item["cap_match"])
                + w.simulated_capacity * (1.0 - item["sim_cap"])
                + w.distance * (item["road_km"] / max_dist)
            )
            score_100 = round(max(0.0, min(100.0, (1.0 - cost) * 100.0)), 1)
            services: List[str] = ["Emergency Department"]
            if int(row.trauma_level) == 1:
                services.extend(["Level-1 Trauma Care", "Surgical Facilities"])
            elif int(row.trauma_level) == 2:
                services.append("Trauma & Surgical Care")
            if bool(row.has_cardiac):
                services.append("Cardiac Care")
            if bool(row.has_stroke):
                services.append("Stroke / Neurology")
            if bool(row.has_burn):
                services.append("Burn Care")
            if bool(row.has_maternity):
                services.append("Maternity / Obstetric")
            if int(row.total_icu_beds) > 0:
                services.append("ICU Facilities")

            explanation = (
                f"Estimated {item['travel_min']:.1f} min ({item['road_km']:.2f} km road path); "
                f"capability match {item['cap_match']:.0%} for P{prio} {raw_etype} (Trauma Level {row.trauma_level}); "
                f"services: {', '.join(services[:4])}; "
                f"simulated capacity: {row.simulated_available_er_beds} ER / {row.simulated_available_icu_beds} ICU beds (confirm before transport)."
            )
            recs.append(
                HospitalRecommendation(
                    rank=0,
                    hospital_id=str(row.hospital_id),
                    name=str(row.name),
                    zone=str(row.zone),
                    area=str(row.area),
                    hospital_type=str(row.hospital_type),
                    trauma_level=int(row.trauma_level),
                    lat=float(row.lat),
                    lon=float(row.lon),
                    straight_line_km=item["geo_km"],
                    road_distance_km=item["road_km"],
                    estimated_travel_min=item["travel_min"],
                    capability_match_score=item["cap_match"],
                    simulated_capacity_score=item["sim_cap"],
                    simulated_available_er_beds=int(row.simulated_available_er_beds),
                    simulated_available_icu_beds=int(row.simulated_available_icu_beds),
                    capacity_source=str(row.capacity_source),
                    composite_score_100=score_100,
                    route_result=item["route"],
                    explanation=explanation,
                    disclaimer=self.CLINICAL_DISCLAIMER,
                    address=f"{row.area}, {row.zone} Zone, Bengaluru, Karnataka",
                    relevant_services=tuple(services),
                )
            )

        recs.sort(key=lambda r: (-r.composite_score_100, r.estimated_travel_min))
        for idx, rec in enumerate(recs[:top_k], start=1):
            rec.rank = idx
        return recs[:top_k]
