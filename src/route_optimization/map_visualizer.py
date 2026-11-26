"""Interactive Folium map builders for Bengaluru emergency mobility."""

from __future__ import annotations

from typing import Dict, Iterable, List, Optional, Tuple

import folium
import pandas as pd

from configs.settings import get_settings
from src.route_optimization.road_network import BengaluruRoadNetwork
from src.route_optimization.routing_engine import RouteResult


def _congestion_color(congestion: float, is_closed: bool = False) -> str:
    if is_closed:
        return "#1f2937"
    if congestion < 0.35:
        return "#22c55e"
    if congestion < 0.60:
        return "#eab308"
    if congestion < 0.80:
        return "#f97316"
    return "#ef4444"


def build_bengaluru_map(
    network: BengaluruRoadNetwork,
    hospitals_df: Optional[pd.DataFrame] = None,
    ambulances_df: Optional[pd.DataFrame] = None,
    incidents_df: Optional[pd.DataFrame] = None,
    routes: Optional[Dict[str, RouteResult]] = None,
    show_road_congestion: bool = True,
    center: Optional[Tuple[float, float]] = None,
    zoom_start: int = 12,
) -> folium.Map:
    """Create a rich interactive Folium map of Bengaluru with congestion, entities, and routes."""
    settings = get_settings()
    map_center = center or (settings.center_lat, settings.center_lon)
    m = folium.Map(location=map_center, zoom_start=zoom_start, tiles="OpenStreetMap")

    if show_road_congestion:
        edge_df = network.to_edges_summary_df()
        road_layer = folium.FeatureGroup(name="Road Network & Simulated Congestion", show=True)
        for row in edge_df.itertuples(index=False):
            color = _congestion_color(float(row.current_congestion), bool(row.is_closed))
            status_txt = "CLOSED" if row.is_closed else f"{row.current_congestion:.0%} congestion ({row.effective_speed_kmph:.1f} km/h)"
            folium.PolyLine(
                locations=[(row.lat1, row.lon1), (row.lat2, row.lon2)],
                color=color,
                weight=3.2 if row.road_type in ("expressway", "arterial") else 2.0,
                opacity=0.65,
                dash_array="6 4" if row.is_closed else None,
                tooltip=f"{row.road_name} [{row.road_type}] — {status_txt}",
            ).add_to(road_layer)
        road_layer.add_to(m)

    if hospitals_df is not None and not hospitals_df.empty:
        hosp_layer = folium.FeatureGroup(name="Hospitals (Simulated Capacity)", show=True)
        for row in hospitals_df.itertuples(index=False):
            popup_html = (
                f"<b>{row.name}</b><br>"
                f"Zone: {row.zone} ({row.area})<br>"
                f"Trauma Level: {row.trauma_level} | Type: {row.hospital_type}<br>"
                f"Simulated ER Beds: {row.simulated_available_er_beds}/{row.total_er_beds}<br>"
                f"Simulated ICU Beds: {row.simulated_available_icu_beds}/{row.total_icu_beds}"
            )
            folium.Marker(
                location=[float(row.lat), float(row.lon)],
                tooltip=f"Hospital: {row.name}",
                popup=folium.Popup(popup_html, max_width=280),
                icon=folium.Icon(color="blue", icon="plus-sign", prefix="glyphicon"),
            ).add_to(hosp_layer)
        hosp_layer.add_to(m)

    if ambulances_df is not None and not ambulances_df.empty:
        amb_layer = folium.FeatureGroup(name="Ambulance Fleet", show=True)
        status_colors = {"available": "green", "on_mission": "orange", "maintenance": "gray"}
        for row in ambulances_df.itertuples(index=False):
            color = status_colors.get(str(row.status), "gray")
            popup_html = (
                f"<b>{row.ambulance_id} ({row.call_sign})</b><br>"
                f"Type: {row.unit_type} | Status: {row.status}<br>"
                f"Station: {row.base_station} ({row.zone})"
            )
            folium.Marker(
                location=[float(row.lat), float(row.lon)],
                tooltip=f"Ambulance {row.ambulance_id} [{row.unit_type} - {row.status}]",
                popup=folium.Popup(popup_html, max_width=260),
                icon=folium.Icon(color=color, icon="bed", prefix="glyphicon"),
            ).add_to(amb_layer)
        amb_layer.add_to(m)

    if incidents_df is not None and not incidents_df.empty:
        inc_layer = folium.FeatureGroup(name="Emergency Incidents", show=True)
        prio_color = {1: "#dc2626", 2: "#f97316", 3: "#ca8a04"}
        for row in incidents_df.itertuples(index=False):
            p = int(row.priority)
            folium.CircleMarker(
                location=[float(row.lat), float(row.lon)],
                radius=8 if p == 1 else 6,
                color=prio_color.get(p, "#dc2626"),
                fill=True,
                fill_opacity=0.85,
                tooltip=f"{row.incident_id}: {row.emergency_type} (P{p}, {row.zone})",
                popup=folium.Popup(
                    f"<b>{row.incident_id}</b><br>"
                    f"Type: {row.emergency_type} | Priority: {p}<br>"
                    f"Area: {row.area} ({row.zone})<br>"
                    f"Status: {row.status}",
                    max_width=260,
                ),
            ).add_to(inc_layer)
        inc_layer.add_to(m)

    if routes:
        route_styles = {
            "shortest_distance": ("#6b7280", "Shortest Distance (Dijkstra)", "8 6"),
            "fastest_static": ("#8b5cf6", "Fastest Free-Flow", "4 4"),
            "traffic_aware": ("#2563eb", "Traffic-Aware Optimized (A*)", None),
            "traffic_aware_astar": ("#2563eb", "Traffic-Aware Optimized (A*)", None),
            "hospital_leg": ("#059669", "Incident -> Hospital Route (A*)", None),
            "route_1": ("#2563eb", "Route 1: Recommended (Fastest Traffic-Aware)", None),
            "route_2": ("#8b5cf6", "Route 2: Alternative Route", "6 4"),
            "route_3": ("#6b7280", "Route 3: Alternative Route", "3 5"),
        }
        route_layer = folium.FeatureGroup(name="Recommended Routes", show=True)
        for key, res in routes.items():
            if not res.reachable or len(res.coordinates) < 2:
                continue
            color, label, dash = route_styles.get(key, ("#2563eb", key, None))
            folium.PolyLine(
                locations=res.coordinates,
                color=color,
                weight=6.0 if ("traffic" in key or "hospital" in key or key == "route_1") else 3.5,
                opacity=0.9,
                dash_array=dash,
                tooltip=f"{label}: {res.total_distance_km:.2f} km | {res.estimated_time_min:.1f} min (est.)",
            ).add_to(route_layer)
        route_layer.add_to(m)

    folium.LayerControl(collapsed=False).add_to(m)
    return m
