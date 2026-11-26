"""Bengaluru road network graph builder with spatial snapping and dynamic traffic weights."""

from __future__ import annotations

from typing import Dict, Iterable, List, Optional, Set, Tuple

import networkx as nx
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from shapely.geometry import LineString, Point

from configs.settings import get_settings
from src.utils.geo import clamp, haversine_km
from src.utils.logger import get_logger
from src.utils.validators import validate_bengaluru_coordinates

logger = get_logger(__name__)

WEATHER_SPEED_FACTOR = {
    "Clear": 1.00,
    "Cloudy": 0.96,
    "Mist/Fog": 0.86,
    "Light Rain": 0.82,
    "Heavy Rain": 0.68,
}


class BengaluruRoadNetwork:
    """In-memory NetworkX road graph for Bengaluru with spatial node snapping."""

    def __init__(self, nodes_df: pd.DataFrame, edges_df: pd.DataFrame) -> None:
        self.nodes_df = nodes_df.copy()
        self.edges_df = edges_df.copy()
        self.graph: nx.Graph = nx.Graph()
        self._node_ids: List[str] = []
        self._node_coords: Dict[str, Tuple[float, float]] = {}
        self._kdtree: Optional[cKDTree] = None
        self._build_graph()

    def _build_graph(self) -> None:
        for row in self.nodes_df.itertuples(index=False):
            nid = str(row.node_id)
            lat, lon = float(row.lat), float(row.lon)
            self.graph.add_node(
                nid,
                name=str(row.name),
                zone=str(row.zone),
                lat=lat,
                lon=lon,
                is_major_junction=bool(row.is_major_junction),
                geometry=Point(lon, lat),
            )
            self._node_ids.append(nid)
            self._node_coords[nid] = (lat, lon)

        coords_array = np.array([self._node_coords[nid] for nid in self._node_ids], dtype=float)
        if len(coords_array) > 0:
            self._kdtree = cKDTree(coords_array)

        for row in self.edges_df.itertuples(index=False):
            u = str(row.source_node)
            v = str(row.target_node)
            if u not in self._node_coords or v not in self._node_coords:
                continue
            lat1, lon1 = self._node_coords[u]
            lat2, lon2 = self._node_coords[v]
            length_km = float(row.length_km)
            speed_limit = float(row.speed_limit_kmph)
            base_cong = float(row.base_congestion)
            free_flow_min = (length_km / max(speed_limit, 5.0)) * 60.0
            default_speed = speed_limit * (1.0 - 0.72 * (base_cong ** 1.15))
            default_time_min = (length_km / max(default_speed, 6.0)) * 60.0

            self.graph.add_edge(
                u,
                v,
                edge_id=str(row.edge_id),
                road_name=str(row.road_name),
                road_type=str(row.road_type),
                zone=str(row.zone),
                length_km=length_km,
                lanes=int(row.lanes),
                speed_limit_kmph=speed_limit,
                base_congestion=base_cong,
                current_congestion=base_cong,
                free_flow_time_min=free_flow_min,
                traffic_time_min=default_time_min,
                effective_speed_kmph=max(6.0, default_speed),
                is_closed=False,
                geometry=LineString([(lon1, lat1), (lon2, lat2)]),
            )

        if self.graph.number_of_nodes() > 0 and not nx.is_connected(self.graph):
            logger.warning("Road network has multiple components; connecting components safely.")
            self._ensure_connected()

        logger.info(
            "Built Bengaluru road graph: %d nodes, %d edges (connected=%s).",
            self.graph.number_of_nodes(),
            self.graph.number_of_edges(),
            nx.is_connected(self.graph) if self.graph.number_of_nodes() > 0 else False,
        )

    def _ensure_connected(self) -> None:
        """Connect disconnected graph components by linking closest node pairs."""
        components = [list(c) for c in nx.connected_components(self.graph)]
        while len(components) > 1:
            comp_a = components[0]
            best_pair: Optional[Tuple[str, str, float]] = None
            for comp_b in components[1:]:
                for u in comp_a:
                    lat1, lon1 = self._node_coords[u]
                    for v in comp_b:
                        lat2, lon2 = self._node_coords[v]
                        d = haversine_km(lat1, lon1, lat2, lon2)
                        if best_pair is None or d < best_pair[2]:
                            best_pair = (u, v, d)
            if best_pair is None:
                break
            u, v, d_km = best_pair
            length_km = round(max(0.3, d_km * 1.18), 3)
            self.graph.add_edge(
                u,
                v,
                edge_id=f"E_BRIDGE_{u}_{v}",
                road_name=f"Emergency Bridge {u}-{v}",
                road_type="collector",
                zone=self.graph.nodes[u]["zone"],
                length_km=length_km,
                lanes=2,
                speed_limit_kmph=30.0,
                base_congestion=0.40,
                current_congestion=0.40,
                free_flow_time_min=(length_km / 30.0) * 60.0,
                traffic_time_min=(length_km / 20.0) * 60.0,
                effective_speed_kmph=20.0,
                is_closed=False,
                geometry=LineString(
                    [
                        (self._node_coords[u][1], self._node_coords[u][0]),
                        (self._node_coords[v][1], self._node_coords[v][0]),
                    ]
                ),
            )
            components = [list(c) for c in nx.connected_components(self.graph)]

    def snap_to_node(self, lat: float, lon: float) -> Tuple[str, float]:
        """Snap valid Bengaluru (lat, lon) to nearest road node and return (node_id, snap_distance_km)."""
        valid_lat, valid_lon = validate_bengaluru_coordinates(lat, lon)
        if self._kdtree is None:
            raise RuntimeError("Road network has no nodes.")
        _, idx = self._kdtree.query([valid_lat, valid_lon])
        nid = self._node_ids[int(idx)]
        nlat, nlon = self._node_coords[nid]
        return nid, haversine_km(valid_lat, valid_lon, nlat, nlon)

    def get_node_coords(self, node_id: str) -> Tuple[float, float]:
        """Return (lat, lon) for a node ID."""
        return self._node_coords[node_id]

    def apply_traffic_conditions(
        self,
        hour: int = 18,
        weather_condition: str = "Clear",
        traffic_multiplier: float = 1.0,
        zone_congestion_overrides: Optional[Dict[str, float]] = None,
        edge_congestion_predictions: Optional[Dict[str, float]] = None,
        closed_edge_ids: Optional[Iterable[str]] = None,
    ) -> None:
        """Update dynamic edge congestion, effective speed, travel times, and road closures."""
        closed_set: Set[str] = set(closed_edge_ids or [])
        weather_factor = WEATHER_SPEED_FACTOR.get(weather_condition, 1.0)
        zone_overrides = zone_congestion_overrides or {}
        edge_preds = edge_congestion_predictions or {}

        # Peak hour diurnal multiplier if no explicit edge predictions supplied
        morning_peak = float(np.exp(-((hour - 9.5) ** 2) / (2 * 1.6 ** 2)))
        evening_peak = float(np.exp(-((hour - 18.8) ** 2) / (2 * 2.1 ** 2)))
        diurnal_bump = 0.22 * max(morning_peak, evening_peak)

        for _, _, data in self.graph.edges(data=True):
            eid = data["edge_id"]
            if eid in closed_set:
                data["is_closed"] = True
                data["current_congestion"] = 1.0
                data["effective_speed_kmph"] = 0.0
                data["traffic_time_min"] = 1e6
                continue

            data["is_closed"] = False
            if eid in edge_preds:
                cong = float(edge_preds[eid])
            else:
                base_c = float(data["base_congestion"])
                zone_boost = float(zone_overrides.get(data["zone"], 0.0))
                cong = (base_c + diurnal_bump + zone_boost) * float(traffic_multiplier)

            cong = clamp(cong, 0.05, 0.96)
            speed_limit = float(data["speed_limit_kmph"])
            eff_speed = speed_limit * (1.0 - 0.76 * (cong ** 1.15)) * weather_factor
            eff_speed = clamp(eff_speed, 5.5, speed_limit)

            data["current_congestion"] = round(cong, 4)
            data["effective_speed_kmph"] = round(eff_speed, 2)
            data["traffic_time_min"] = round((float(data["length_km"]) / eff_speed) * 60.0, 3)

    def to_edges_summary_df(self) -> pd.DataFrame:
        """Export current dynamic edge state as a DataFrame for maps and diagnostics."""
        rows = []
        for u, v, data in self.graph.edges(data=True):
            lat1, lon1 = self._node_coords[u]
            lat2, lon2 = self._node_coords[v]
            rows.append(
                {
                    "edge_id": data["edge_id"],
                    "source_node": u,
                    "target_node": v,
                    "road_name": data["road_name"],
                    "road_type": data["road_type"],
                    "zone": data["zone"],
                    "length_km": data["length_km"],
                    "speed_limit_kmph": data["speed_limit_kmph"],
                    "current_congestion": data["current_congestion"],
                    "effective_speed_kmph": data["effective_speed_kmph"],
                    "traffic_time_min": data["traffic_time_min"],
                    "is_closed": data["is_closed"],
                    "lat1": lat1,
                    "lon1": lon1,
                    "lat2": lat2,
                    "lon2": lon2,
                }
            )
        return pd.DataFrame(rows)


def try_fetch_osmnx_summary() -> Optional[Dict[str, int]]:
    """Optional OSMnx hook when USE_OSMNX_LIVE=true; falls back safely if unavailable."""
    settings = get_settings()
    if not settings.use_osmnx_live:
        return None
    try:
        import osmnx as ox  # type: ignore

        g = ox.graph_from_point(
            (settings.center_lat, settings.center_lon), dist=1500, network_type="drive"
        )
        return {"nodes": g.number_of_nodes(), "edges": g.number_of_edges()}
    except Exception as exc:
        logger.warning("OSMnx live fetch unavailable (%s); using local Bengaluru road graph.", exc)
        return None
