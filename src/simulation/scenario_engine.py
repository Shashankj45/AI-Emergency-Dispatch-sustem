"""Scenario simulation engine comparing baseline vs. AI-optimized emergency dispatch."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from configs.settings import get_settings
from src.dispatch_optimization.allocator import AmbulanceDispatcher
from src.hospital_recommendation.recommender import HospitalRecommender
from src.route_optimization.road_network import BengaluruRoadNetwork
from src.route_optimization.routing_engine import RouteOptimizer
from src.utils.geo import BENGALURU_ZONE_CENTERS, clamp, classify_bengaluru_zone, haversine_km
from src.utils.logger import get_logger
from src.utils.validators import VALID_WEATHER_CONDITIONS, validate_choice, validate_finite_number

logger = get_logger(__name__)


@dataclass
class ScenarioConfig:
    """User-configurable simulation parameters."""

    name: str = "Evening Peak Monsoon Surge"
    num_incidents: int = 18
    hour: int = 18
    weather_condition: str = "Light Rain"
    traffic_multiplier: float = 1.15
    fleet_availability_pct: float = 85.0
    fleet_distribution: str = "current"  # "current", "demand_balanced", "centralized"
    closed_edge_ids: List[str] = field(default_factory=list)
    hospital_capacity_factor: float = 1.0
    random_seed: int = 42


@dataclass
class SimulationSummary:
    """Before-and-after metrics from a scenario simulation run (SIMULATED OUTCOMES)."""

    scenario_name: str
    is_simulation: bool
    disclaimer: str
    num_incidents: int
    available_ambulances: int
    baseline_avg_response_min: float
    optimized_avg_response_min: float
    baseline_p90_response_min: float
    optimized_p90_response_min: float
    avg_time_saved_min: float
    pct_time_reduction: float
    baseline_total_distance_km: float
    optimized_total_distance_km: float
    ambulance_utilization_pct: float
    baseline_unserved: int
    optimized_unserved: int
    baseline_sla_12min_pct: float
    optimized_sla_12min_pct: float
    allocation_efficiency_pct: float
    per_incident_df: pd.DataFrame


class ScenarioSimulator:
    """Runs controlled before-and-after simulations on the Bengaluru road network."""

    SIM_DISCLAIMER = (
        "SIMULATION RESULTS ONLY: These metrics reflect modeled behavior under synthetic "
        "traffic, fleet, and hospital assumptions and do not represent verified real-world outcomes."
    )

    def __init__(
        self,
        network: BengaluruRoadNetwork,
        ambulances_df: pd.DataFrame,
        hospitals_df: pd.DataFrame,
        incidents_df: pd.DataFrame,
    ) -> None:
        self.network = network
        self.base_ambulances = ambulances_df.copy()
        self.base_hospitals = hospitals_df.copy()
        self.base_incidents = incidents_df.copy()

    def _prepare_fleet(self, config: ScenarioConfig, rng: np.random.Generator) -> pd.DataFrame:
        fleet = self.base_ambulances.copy()
        pct = validate_finite_number(config.fleet_availability_pct, "Fleet availability %", 10.0, 100.0)
        # Reassign statuses reproducibly according to availability %
        n_total = len(fleet)
        n_avail = max(1, int(round((pct / 100.0) * n_total)))
        perm = rng.permutation(n_total)
        fleet["status"] = "on_mission"
        fleet.iloc[perm[:n_avail], fleet.columns.get_loc("status")] = "available"

        if config.fleet_distribution == "demand_balanced":
            # Weight fleet positioning toward high-demand East/South/Central zones
            zone_weights = [("East", 0.28), ("South", 0.28), ("Central", 0.20), ("West", 0.14), ("North", 0.10)]
            zones = [z for z, _ in zone_weights]
            probs = [p for _, p in zone_weights]
            for idx in range(len(fleet)):
                z = str(rng.choice(zones, p=probs))
                z_lat, z_lon = BENGALURU_ZONE_CENTERS[z]
                lat = clamp(z_lat + float(rng.normal(0, 0.025)), 12.83, 13.12)
                lon = clamp(z_lon + float(rng.normal(0, 0.025)), 77.47, 77.75)
                nid, _ = self.network.snap_to_node(lat, lon)
                fleet.iat[idx, fleet.columns.get_loc("lat")] = round(lat, 6)
                fleet.iat[idx, fleet.columns.get_loc("lon")] = round(lon, 6)
                fleet.iat[idx, fleet.columns.get_loc("zone")] = classify_bengaluru_zone(lat, lon)
                fleet.iat[idx, fleet.columns.get_loc("nearest_node_id")] = nid
        elif config.fleet_distribution == "centralized":
            c_lat, c_lon = BENGALURU_ZONE_CENTERS["Central"]
            for idx in range(len(fleet)):
                lat = clamp(c_lat + float(rng.normal(0, 0.018)), 12.88, 13.06)
                lon = clamp(c_lon + float(rng.normal(0, 0.018)), 77.52, 77.67)
                nid, _ = self.network.snap_to_node(lat, lon)
                fleet.iat[idx, fleet.columns.get_loc("lat")] = round(lat, 6)
                fleet.iat[idx, fleet.columns.get_loc("lon")] = round(lon, 6)
                fleet.iat[idx, fleet.columns.get_loc("zone")] = classify_bengaluru_zone(lat, lon)
                fleet.iat[idx, fleet.columns.get_loc("nearest_node_id")] = nid

        return fleet

    def _prepare_hospitals(self, config: ScenarioConfig) -> pd.DataFrame:
        hosp = self.base_hospitals.copy()
        factor = validate_finite_number(config.hospital_capacity_factor, "Hospital capacity factor", 0.1, 2.0)
        hosp["simulated_available_er_beds"] = np.clip(
            np.round(hosp["simulated_available_er_beds"] * factor).astype(int),
            0,
            hosp["total_er_beds"],
        )
        hosp["simulated_available_icu_beds"] = np.clip(
            np.round(hosp["simulated_available_icu_beds"] * factor).astype(int),
            0,
            hosp["total_icu_beds"],
        )
        return hosp

    def _sample_incidents(self, config: ScenarioConfig, rng: np.random.Generator) -> pd.DataFrame:
        max_inc = get_settings().max_incidents_per_simulation
        n_inc = int(validate_finite_number(config.num_incidents, "Number of incidents", 1, max_inc))
        replace = n_inc > len(self.base_incidents)
        sampled = self.base_incidents.sample(n=n_inc, replace=replace, random_state=int(rng.integers(0, 100000))).copy()
        sampled = sampled.reset_index(drop=True)
        sampled["incident_id"] = [f"SIM_INC_{i + 1:03d}" for i in range(n_inc)]
        return sampled

    def run(self, config: ScenarioConfig) -> SimulationSummary:
        """Execute baseline vs. optimized dispatch simulation under identical scenario conditions."""
        validate_choice(config.weather_condition, VALID_WEATHER_CONDITIONS, "Weather condition")
        validate_finite_number(config.hour, "Hour", 0, 23)
        validate_finite_number(config.traffic_multiplier, "Traffic multiplier", 0.5, 2.5)

        rng = np.random.default_rng(config.random_seed)
        self.network.apply_traffic_conditions(
            hour=int(config.hour),
            weather_condition=config.weather_condition,
            traffic_multiplier=float(config.traffic_multiplier),
            closed_edge_ids=config.closed_edge_ids,
        )

        fleet = self._prepare_fleet(config, rng)
        hospitals = self._prepare_hospitals(config)
        incidents = self._sample_incidents(config, rng)

        router = RouteOptimizer(self.network)
        dispatcher = AmbulanceDispatcher(self.network)
        hospital_rec = HospitalRecommender(self.network)

        avail_fleet = fleet[fleet["status"] == "available"].copy().reset_index(drop=True)
        n_avail = len(avail_fleet)

        # --- BASELINE: FIFO + nearest Haversine ambulance + shortest-distance Dijkstra route ---
        used_baseline: set[str] = set()
        baseline_records: Dict[str, Dict[str, Any]] = {}

        for inc in incidents.itertuples(index=False):
            remaining = avail_fleet[~avail_fleet["ambulance_id"].isin(used_baseline)]
            if remaining.empty:
                baseline_records[str(inc.incident_id)] = {
                    "amb_id": None,
                    "time_min": np.nan,
                    "dist_km": np.nan,
                    "status": "unserved",
                }
                continue

            # Nearest Euclidean/Haversine ambulance
            dists = [
                (
                    haversine_km(float(r.lat), float(r.lon), float(inc.lat), float(inc.lon)),
                    r,
                )
                for r in remaining.itertuples(index=False)
            ]
            dists.sort(key=lambda x: x[0])
            chosen = dists[0][1]
            used_baseline.add(str(chosen.ambulance_id))

            a_node, a_snap = self.network.snap_to_node(float(chosen.lat), float(chosen.lon))
            i_node, i_snap = self.network.snap_to_node(float(inc.lat), float(inc.lon))
            route = router.find_route(a_node, i_node, mode="shortest_distance", algorithm="dijkstra")
            if not route.reachable:
                baseline_records[str(inc.incident_id)] = {
                    "amb_id": str(chosen.ambulance_id),
                    "time_min": np.nan,
                    "dist_km": np.nan,
                    "status": "unserved",
                }
                continue

            snap_min = ((a_snap + i_snap) / 18.0) * 60.0
            baseline_records[str(inc.incident_id)] = {
                "amb_id": str(chosen.ambulance_id),
                "time_min": round(route.estimated_time_min + snap_min, 2),
                "dist_km": round(route.total_distance_km + a_snap + i_snap, 3),
                "status": "assigned",
            }

        # --- OPTIMIZED: Priority-weighted Hungarian matching + A* traffic-aware routing ---
        opt_assignments = dispatcher.allocate_multi_incident(incidents, avail_fleet)
        opt_lookup = {a.incident_id: a for a in opt_assignments}

        # Combine per-incident results + top hospital ETA
        rows = []
        for inc in incidents.itertuples(index=False):
            iid = str(inc.incident_id)
            base = baseline_records[iid]
            opt = opt_lookup[iid]
            hosp_recs = hospital_rec.recommend(
                float(inc.lat),
                float(inc.lon),
                str(inc.emergency_type),
                int(inc.priority),
                hospitals,
                require_er_bed=True,
                top_k=1,
            )
            top_hosp = hosp_recs[0] if hosp_recs else None

            rows.append(
                {
                    "incident_id": iid,
                    "zone": str(inc.zone),
                    "emergency_type": str(inc.emergency_type),
                    "priority": int(inc.priority),
                    "baseline_ambulance": base["amb_id"],
                    "baseline_response_min": base["time_min"],
                    "baseline_distance_km": base["dist_km"],
                    "baseline_status": base["status"],
                    "optimized_ambulance": opt.assigned_ambulance_id,
                    "optimized_unit_type": opt.unit_type,
                    "optimized_response_min": opt.estimated_travel_min if opt.status == "assigned" else np.nan,
                    "optimized_distance_km": opt.road_distance_km if opt.status == "assigned" else np.nan,
                    "optimized_score": opt.composite_score_100,
                    "optimized_status": opt.status,
                    "recommended_hospital": top_hosp.name if top_hosp else "No ER Bed Available",
                    "hospital_eta_min": top_hosp.estimated_travel_min if top_hosp else np.nan,
                    "time_saved_min": (
                        round(base["time_min"] - opt.estimated_travel_min, 2)
                        if (base["status"] == "assigned" and opt.status == "assigned" and opt.estimated_travel_min is not None)
                        else np.nan
                    ),
                }
            )

        per_df = pd.DataFrame(rows)
        base_served = per_df[per_df["baseline_status"] == "assigned"]["baseline_response_min"].dropna()
        opt_served = per_df[per_df["optimized_status"] == "assigned"]["optimized_response_min"].dropna()

        base_avg = float(base_served.mean()) if not base_served.empty else 0.0
        opt_avg = float(opt_served.mean()) if not opt_served.empty else 0.0
        base_p90 = float(np.percentile(base_served, 90)) if not base_served.empty else 0.0
        opt_p90 = float(np.percentile(opt_served, 90)) if not opt_served.empty else 0.0

        time_saved = round(base_avg - opt_avg, 2)
        pct_red = round(((base_avg - opt_avg) / base_avg) * 100.0, 2) if base_avg > 0 else 0.0

        base_dist = float(per_df["baseline_distance_km"].dropna().sum())
        opt_dist = float(per_df["optimized_distance_km"].dropna().sum())

        n_opt_served = int((per_df["optimized_status"] == "assigned").sum())
        n_base_served = int((per_df["baseline_status"] == "assigned").sum())
        util_pct = round((min(n_opt_served, n_avail) / max(n_avail, 1)) * 100.0, 1)

        base_sla = round(float((base_served <= 12.0).mean() * 100.0), 1) if not base_served.empty else 0.0
        opt_sla = round(float((opt_served <= 12.0).mean() * 100.0), 1) if not opt_served.empty else 0.0

        opt_scores = per_df["optimized_score"].dropna()
        alloc_eff = round(float(opt_scores.mean()), 1) if not opt_scores.empty else 0.0

        return SimulationSummary(
            scenario_name=config.name,
            is_simulation=True,
            disclaimer=self.SIM_DISCLAIMER,
            num_incidents=len(incidents),
            available_ambulances=n_avail,
            baseline_avg_response_min=round(base_avg, 2),
            optimized_avg_response_min=round(opt_avg, 2),
            baseline_p90_response_min=round(base_p90, 2),
            optimized_p90_response_min=round(opt_p90, 2),
            avg_time_saved_min=time_saved,
            pct_time_reduction=pct_red,
            baseline_total_distance_km=round(base_dist, 2),
            optimized_total_distance_km=round(opt_dist, 2),
            ambulance_utilization_pct=util_pct,
            baseline_unserved=len(incidents) - n_base_served,
            optimized_unserved=len(incidents) - n_opt_served,
            baseline_sla_12min_pct=base_sla,
            optimized_sla_12min_pct=opt_sla,
            allocation_efficiency_pct=alloc_eff,
            per_incident_df=per_df,
        )
