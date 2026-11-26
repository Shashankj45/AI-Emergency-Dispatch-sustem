"""Phase 3 tests: Bengaluru road graph, spatial snapping, Dijkstra/A* routing, and Folium maps."""

from __future__ import annotations

import networkx as nx
import pytest

from src.data_processing.etl_pipeline import load_processed_datasets
from src.route_optimization.map_visualizer import build_bengaluru_map
from src.route_optimization.road_network import BengaluruRoadNetwork
from src.route_optimization.routing_engine import RouteOptimizer
from src.utils.validators import ValidationError


def test_road_network_connected_and_snapping() -> None:
    ds = load_processed_datasets()
    net = BengaluruRoadNetwork(ds["road_nodes"], ds["road_edges"])

    assert net.graph.number_of_nodes() >= 140
    assert net.graph.number_of_edges() >= 250
    assert nx.is_connected(net.graph)

    nid, snap_km = net.snap_to_node(12.9716, 77.5946)
    assert nid in net.graph.nodes
    assert snap_km < 3.0

    with pytest.raises(ValidationError):
        net.snap_to_node(19.0760, 72.8777)  # Mumbai rejected


def test_dijkstra_and_astar_agree_and_respect_traffic_and_closures() -> None:
    ds = load_processed_datasets()
    net = BengaluruRoadNetwork(ds["road_nodes"], ds["road_edges"])
    net.apply_traffic_conditions(hour=18, weather_condition="Heavy Rain", traffic_multiplier=1.15)
    optimizer = RouteOptimizer(net)

    # Majestic (West/Central) to Whitefield ITPL (East)
    cmp_res = optimizer.compare_routes(12.9767, 77.5713, 12.9855, 77.7364)
    astar_res = cmp_res["traffic_aware_astar"]
    dijk_res = cmp_res["traffic_aware_dijkstra"]
    short_res = cmp_res["shortest_distance"]

    assert astar_res.reachable and dijk_res.reachable and short_res.reachable
    # Admissible A* heuristic must match Dijkstra optimal traffic-aware travel time
    assert astar_res.estimated_time_min == pytest.approx(dijk_res.estimated_time_min, abs=0.05)
    # Traffic-aware route should never take longer than shortest-distance route under traffic
    assert astar_res.estimated_time_min <= short_res.estimated_time_min + 0.05

    # Test road closure forces valid detour around closed edge
    first_u, first_v = astar_res.path_nodes[0], astar_res.path_nodes[1]
    closed_edge_id = net.graph[first_u][first_v]["edge_id"]
    net.apply_traffic_conditions(hour=18, closed_edge_ids=[closed_edge_id])
    detour = optimizer.find_route(astar_res.origin_node, astar_res.destination_node, mode="traffic_aware", algorithm="astar")
    assert detour.reachable
    for u, v in zip(detour.path_nodes[:-1], detour.path_nodes[1:]):
        assert net.graph[u][v]["edge_id"] != closed_edge_id


def test_folium_map_renders_with_routes() -> None:
    ds = load_processed_datasets()
    net = BengaluruRoadNetwork(ds["road_nodes"], ds["road_edges"])
    optimizer = RouteOptimizer(net)
    cmp_res = optimizer.compare_routes(12.9352, 77.6245, 12.9587, 77.6489)

    fmap = build_bengaluru_map(
        network=net,
        hospitals_df=ds["hospitals"].head(5),
        ambulances_df=ds["ambulances"].head(5),
        incidents_df=ds["emergency_incidents"].tail(5),
        routes={"traffic_aware": cmp_res["traffic_aware_astar"], "shortest_distance": cmp_res["shortest_distance"]},
    )
    html = fmap.get_root().render()
    assert "leaflet" in html.lower()
