"""Dynamic route optimization using Dijkstra's algorithm and A* search."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta
from itertools import islice
from typing import Dict, List, Optional, Tuple

import networkx as nx

from src.route_optimization.road_network import BengaluruRoadNetwork
from src.utils.geo import haversine_km
from src.utils.validators import validate_bengaluru_coordinates


@dataclass
class RouteResult:
    """Structured route output with comparison metrics."""

    mode: str
    algorithm: str
    origin_node: str
    destination_node: str
    path_nodes: List[str]
    coordinates: List[Tuple[float, float]]
    road_names: List[str]
    total_distance_km: float
    estimated_time_min: float
    free_flow_time_min: float
    avg_congestion: float
    reachable: bool = True
    notes: List[str] = field(default_factory=list)


@dataclass
class RankedRouteOption:
    """Single ranked route recommendation for driver assistance & dispatch."""

    rank: int
    route_key: str
    strategy_name: str
    algorithm: str
    distance_km: float
    estimated_travel_time_min: float
    traffic_congestion_pct: float
    congestion_label: str
    estimated_arrival_time: str
    road_names: List[str]
    path_nodes: List[str]
    coordinates: List[Tuple[float, float]]
    route_result: RouteResult
    is_recommended: bool = False
    eta_disclaimer: str = "Estimated arrival time only (simulated traffic) — not a guaranteed arrival time."


class RouteOptimizer:
    """Computes shortest-distance, fastest-static, and traffic-aware routes on Bengaluru graph."""

    def __init__(self, road_network: BengaluruRoadNetwork) -> None:
        self.network = road_network

    def _active_subgraph(self) -> nx.Graph:
        """Return subgraph excluding closed road edges."""
        open_edges = [
            (u, v)
            for u, v, d in self.network.graph.edges(data=True)
            if not d.get("is_closed", False)
        ]
        sub = nx.Graph()
        sub.add_nodes_from(self.network.graph.nodes(data=True))
        for u, v in open_edges:
            sub.add_edge(u, v, **self.network.graph[u][v])
        return sub

    def _heuristic_distance(self, u: str, v: str) -> float:
        lat1, lon1 = self.network.get_node_coords(u)
        lat2, lon2 = self.network.get_node_coords(v)
        return haversine_km(lat1, lon1, lat2, lon2)

    def _heuristic_time_min(self, u: str, v: str) -> float:
        # Admissible lower bound assuming max expressway speed (75 km/h)
        return (self._heuristic_distance(u, v) / 75.0) * 60.0

    def find_route(
        self,
        origin_node: str,
        destination_node: str,
        mode: str = "traffic_aware",
        algorithm: str = "astar",
    ) -> RouteResult:
        """Find optimal route between two graph nodes using Dijkstra or A*."""
        weight_map = {
            "shortest_distance": "length_km",
            "fastest_static": "free_flow_time_min",
            "traffic_aware": "traffic_time_min",
        }
        if mode not in weight_map:
            raise ValueError(f"Unsupported routing mode: {mode}")

        weight_attr = weight_map[mode]
        subgraph = self._active_subgraph()

        if origin_node == destination_node:
            lat, lon = self.network.get_node_coords(origin_node)
            return RouteResult(
                mode=mode,
                algorithm=algorithm,
                origin_node=origin_node,
                destination_node=destination_node,
                path_nodes=[origin_node],
                coordinates=[(lat, lon)],
                road_names=[],
                total_distance_km=0.0,
                estimated_time_min=0.0,
                free_flow_time_min=0.0,
                avg_congestion=0.0,
                reachable=True,
            )

        try:
            if algorithm.lower() == "dijkstra":
                path = nx.dijkstra_path(subgraph, origin_node, destination_node, weight=weight_attr)
                algo_label = "Dijkstra"
            else:
                heuristic = (
                    self._heuristic_distance
                    if mode == "shortest_distance"
                    else self._heuristic_time_min
                )
                path = nx.astar_path(
                    subgraph,
                    origin_node,
                    destination_node,
                    heuristic=heuristic,
                    weight=weight_attr,
                )
                algo_label = "A*"
        except (nx.NetworkXNoPath, nx.NodeNotFound):
            return RouteResult(
                mode=mode,
                algorithm=algorithm,
                origin_node=origin_node,
                destination_node=destination_node,
                path_nodes=[],
                coordinates=[],
                road_names=[],
                total_distance_km=float("inf"),
                estimated_time_min=float("inf"),
                free_flow_time_min=float("inf"),
                avg_congestion=1.0,
                reachable=False,
                notes=["No open route available under current road closures."],
            )

        total_dist = 0.0
        total_traffic_min = 0.0
        total_free_flow_min = 0.0
        weighted_cong = 0.0
        road_names: List[str] = []

        for u, v in zip(path[:-1], path[1:]):
            edata = subgraph[u][v]
            seg_km = float(edata["length_km"])
            total_dist += seg_km
            total_traffic_min += float(edata["traffic_time_min"])
            total_free_flow_min += float(edata["free_flow_time_min"])
            weighted_cong += float(edata["current_congestion"]) * seg_km
            rname = str(edata["road_name"])
            if not road_names or road_names[-1] != rname:
                road_names.append(rname)

        coords = [self.network.get_node_coords(n) for n in path]
        avg_cong = weighted_cong / max(total_dist, 1e-6)

        return RouteResult(
            mode=mode,
            algorithm=algo_label,
            origin_node=origin_node,
            destination_node=destination_node,
            path_nodes=path,
            coordinates=coords,
            road_names=road_names,
            total_distance_km=round(total_dist, 3),
            estimated_time_min=round(total_traffic_min, 2),
            free_flow_time_min=round(total_free_flow_min, 2),
            avg_congestion=round(avg_cong, 3),
            reachable=True,
        )

    def compare_routes(
        self,
        origin_lat: float,
        origin_lon: float,
        dest_lat: float,
        dest_lon: float,
    ) -> Dict[str, object]:
        """Compare shortest-distance (Dijkstra), fastest-static, and traffic-aware (A*) routes."""
        orig_node, orig_snap_km = self.network.snap_to_node(origin_lat, origin_lon)
        dest_node, dest_snap_km = self.network.snap_to_node(dest_lat, dest_lon)

        shortest = self.find_route(orig_node, dest_node, mode="shortest_distance", algorithm="dijkstra")
        fastest_static = self.find_route(orig_node, dest_node, mode="fastest_static", algorithm="dijkstra")
        traffic_astar = self.find_route(orig_node, dest_node, mode="traffic_aware", algorithm="astar")
        traffic_dijkstra = self.find_route(orig_node, dest_node, mode="traffic_aware", algorithm="dijkstra")

        # Include snap-in / snap-out terminal connector overhead at realistic local speed (18 km/h)
        snap_overhead_min = ((orig_snap_km + dest_snap_km) / 18.0) * 60.0
        for res in (shortest, fastest_static, traffic_astar, traffic_dijkstra):
            if res.reachable:
                res.total_distance_km = round(res.total_distance_km + orig_snap_km + dest_snap_km, 3)
                res.estimated_time_min = round(res.estimated_time_min + snap_overhead_min, 2)
                res.free_flow_time_min = round(res.free_flow_time_min + snap_overhead_min, 2)

        time_saved_vs_shortest = (
            round(shortest.estimated_time_min - traffic_astar.estimated_time_min, 2)
            if (shortest.reachable and traffic_astar.reachable)
            else 0.0
        )

        return {
            "origin_node": orig_node,
            "destination_node": dest_node,
            "snap_overhead_km": round(orig_snap_km + dest_snap_km, 3),
            "shortest_distance": shortest,
            "fastest_static": fastest_static,
            "traffic_aware_astar": traffic_astar,
            "traffic_aware_dijkstra": traffic_dijkstra,
            "estimated_time_saved_min": time_saved_vs_shortest,
        }

    def _build_result_from_path(
        self,
        subgraph: nx.Graph,
        path: List[str],
        mode: str,
        algorithm: str,
        orig_snap_km: float,
        dest_snap_km: float,
    ) -> RouteResult:
        """Compute exact edge metrics and snap overhead for a given simple path."""
        total_dist = 0.0
        total_traffic_min = 0.0
        total_free_flow_min = 0.0
        weighted_cong = 0.0
        road_names: List[str] = []

        for u, v in zip(path[:-1], path[1:]):
            edata = subgraph[u][v]
            seg_km = float(edata["length_km"])
            total_dist += seg_km
            total_traffic_min += float(edata["traffic_time_min"])
            total_free_flow_min += float(edata["free_flow_time_min"])
            weighted_cong += float(edata["current_congestion"]) * seg_km
            rname = str(edata["road_name"])
            if not road_names or road_names[-1] != rname:
                road_names.append(rname)

        snap_overhead_min = ((orig_snap_km + dest_snap_km) / 18.0) * 60.0
        avg_cong = weighted_cong / max(total_dist, 1e-6)
        coords = [self.network.get_node_coords(n) for n in path]

        return RouteResult(
            mode=mode,
            algorithm=algorithm,
            origin_node=path[0],
            destination_node=path[-1],
            path_nodes=path,
            coordinates=coords,
            road_names=road_names,
            total_distance_km=round(total_dist + orig_snap_km + dest_snap_km, 3),
            estimated_time_min=round(total_traffic_min + snap_overhead_min, 2),
            free_flow_time_min=round(total_free_flow_min + snap_overhead_min, 2),
            avg_congestion=round(avg_cong, 3),
            reachable=True,
        )

    @staticmethod
    def _congestion_tier_label(avg_cong: float) -> str:
        if avg_cong < 0.35:
            return "Low"
        if avg_cong < 0.60:
            return "Moderate"
        if avg_cong < 0.80:
            return "High"
        return "Severe"

    def recommend_top_three_routes(
        self,
        origin_lat: float,
        origin_lon: float,
        dest_lat: float,
        dest_lon: float,
        departure_time: Optional[datetime] = None,
    ) -> List[RankedRouteOption]:
        """Return up to 3 genuine, distinct valid routes ranked by estimated travel time & traffic.

        Never invents fake routes: if road closures leave only 1 or 2 reachable paths, returns only those.
        """
        o_lat, o_lon = validate_bengaluru_coordinates(origin_lat, origin_lon)
        d_lat, d_lon = validate_bengaluru_coordinates(dest_lat, dest_lon)
        dep = departure_time or datetime.now()

        orig_node, orig_snap_km = self.network.snap_to_node(o_lat, o_lon)
        dest_node, dest_snap_km = self.network.snap_to_node(d_lat, d_lon)
        subgraph = self._active_subgraph()

        # Collect the 3 core optimization strategies first
        traffic_astar = self.find_route(orig_node, dest_node, mode="traffic_aware", algorithm="astar")
        fastest_static = self.find_route(orig_node, dest_node, mode="fastest_static", algorithm="dijkstra")
        shortest_dist = self.find_route(orig_node, dest_node, mode="shortest_distance", algorithm="dijkstra")

        if not traffic_astar.reachable and not shortest_dist.reachable and not fastest_static.reachable:
            return []

        snap_overhead_min = ((orig_snap_km + dest_snap_km) / 18.0) * 60.0
        for res in (traffic_astar, fastest_static, shortest_dist):
            if res.reachable:
                res.total_distance_km = round(res.total_distance_km + orig_snap_km + dest_snap_km, 3)
                res.estimated_time_min = round(res.estimated_time_min + snap_overhead_min, 2)
                res.free_flow_time_min = round(res.free_flow_time_min + snap_overhead_min, 2)

        unique_candidates: Dict[Tuple[str, ...], Tuple[str, RouteResult]] = {}
        strategy_entries = [
            ("Traffic-Aware Optimized (A*)", traffic_astar),
            ("Fastest Static Estimate (Dijkstra)", fastest_static),
            ("Shortest-Distance Route (Dijkstra)", shortest_dist),
        ]
        for label, res in strategy_entries:
            if not res.reachable or not res.path_nodes:
                continue
            key = tuple(res.path_nodes)
            if key not in unique_candidates:
                unique_candidates[key] = (label, res)
            else:
                prev_lbl, prev_res = unique_candidates[key]
                short_tag = label.split(" (")[0]
                if short_tag not in prev_lbl:
                    unique_candidates[key] = (f"{prev_lbl} + {short_tag}", prev_res)

        # If distinct corridors exist on the graph and < 3 unique routes found, inspect genuine simple paths
        if len(unique_candidates) < 3 and orig_node != dest_node:
            try:
                simple_gen = nx.shortest_simple_paths(subgraph, orig_node, dest_node, weight="traffic_time_min")
                for alt_path in islice(simple_gen, 8):
                    pkey = tuple(alt_path)
                    if pkey not in unique_candidates:
                        alt_res = self._build_result_from_path(
                            subgraph,
                            list(alt_path),
                            mode="traffic_aware_alt",
                            algorithm="Yen-SimplePath",
                            orig_snap_km=orig_snap_km,
                            dest_snap_km=dest_snap_km,
                        )
                        unique_candidates[pkey] = ("Alternative Traffic-Aware Corridor", alt_res)
                    if len(unique_candidates) >= 3:
                        break
            except (nx.NetworkXNoPath, nx.NodeNotFound):
                pass

        # Sort valid routes by traffic-aware estimated travel time, then congestion, then distance
        ordered = sorted(
            unique_candidates.values(),
            key=lambda pair: (pair[1].estimated_time_min, pair[1].avg_congestion, pair[1].total_distance_km),
        )[:3]

        ranked_options: List[RankedRouteOption] = []
        for idx, (label, res) in enumerate(ordered, start=1):
            eta_dt = dep + timedelta(minutes=res.estimated_time_min)
            eta_str = f"~{eta_dt.strftime('%H:%M')} (est. {res.estimated_time_min:.1f} min — not guaranteed)"
            full_coords = [(o_lat, o_lon)] + list(res.coordinates) + [(d_lat, d_lon)]
            ranked_options.append(
                RankedRouteOption(
                    rank=idx,
                    route_key=f"route_{idx}",
                    strategy_name=label,
                    algorithm=res.algorithm,
                    distance_km=res.total_distance_km,
                    estimated_travel_time_min=res.estimated_time_min,
                    traffic_congestion_pct=round(res.avg_congestion * 100.0, 1),
                    congestion_label=self._congestion_tier_label(res.avg_congestion),
                    estimated_arrival_time=eta_str,
                    road_names=res.road_names,
                    path_nodes=res.path_nodes,
                    coordinates=full_coords,
                    route_result=res,
                    is_recommended=(idx == 1),
                )
            )
        return ranked_options
