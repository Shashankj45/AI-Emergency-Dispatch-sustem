"""Dynamic route optimization using Dijkstra's algorithm and A* search."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import networkx as nx

from src.route_optimization.road_network import BengaluruRoadNetwork
from src.utils.geo import haversine_km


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
