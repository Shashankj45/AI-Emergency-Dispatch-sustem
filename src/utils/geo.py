"""Geospatial distance and Bengaluru zone classification helpers."""

from __future__ import annotations

import math
from typing import Tuple

EARTH_RADIUS_KM = 6371.0088

# Zone centroids across Bengaluru (Central, East, North, South, West)
BENGALURU_ZONE_CENTERS = {
    "Central": (12.9716, 77.5946),   # MG Road / Vidhana Soudha / Majestic
    "East": (12.9784, 77.7100),      # Indiranagar / KR Puram / Whitefield / Marathahalli
    "North": (13.0450, 77.5950),     # Hebbal / Yelahanka / Sahakarnagar
    "South": (12.9010, 77.6010),     # Jayanagar / BTM / Koramangala / Electronic City corridor
    "West": (12.9810, 77.5200),      # Rajajinagar / Vijayanagar / Peenya / Kengeri
}


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Compute great-circle Haversine distance in kilometers between two WGS84 coordinates."""
    phi1, lam1, phi2, lam2 = map(math.radians, (lat1, lon1, lat2, lon2))
    dphi = phi2 - phi1
    dlam = lam2 - lam1
    a = math.sin(dphi / 2.0) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlam / 2.0) ** 2
    c = 2.0 * math.atan2(math.sqrt(a), math.sqrt(1.0 - a))
    return EARTH_RADIUS_KM * c


def classify_bengaluru_zone(lat: float, lon: float) -> str:
    """Assign a Bengaluru zone ('Central', 'East', 'North', 'South', 'West') by nearest anchor."""
    central_dist = haversine_km(lat, lon, *BENGALURU_ZONE_CENTERS["Central"])
    if central_dist <= 3.6:
        return "Central"

    best_zone = "Central"
    best_dist = float("inf")
    for zone, (z_lat, z_lon) in BENGALURU_ZONE_CENTERS.items():
        if zone == "Central":
            continue
        dist = haversine_km(lat, lon, z_lat, z_lon)
        if dist < best_dist:
            best_dist = dist
            best_zone = zone
    return best_zone


def estimate_travel_minutes(distance_km: float, speed_kmph: float) -> float:
    """Convert distance (km) and speed (km/h) to minutes safely."""
    safe_speed = max(float(speed_kmph), 3.0)
    return (max(float(distance_km), 0.0) / safe_speed) * 60.0


def clamp(value: float, low: float, high: float) -> float:
    """Clamp numeric value into [low, high]."""
    return max(low, min(high, value))


def format_coord_pair(lat: float, lon: float) -> Tuple[float, float]:
    """Round coordinate pair consistently to 6 decimal places."""
    return round(float(lat), 6), round(float(lon), 6)
