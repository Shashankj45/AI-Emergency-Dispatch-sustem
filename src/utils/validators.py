"""Input validation and security sanitization utilities."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Iterable, Tuple

from configs.settings import get_settings


class ValidationError(ValueError):
    """Raised when user or dataset inputs fail domain or security validation."""


VALID_EMERGENCY_TYPES = frozenset(
    {
        "Cardiac",
        "Trauma/RTA",
        "Stroke",
        "Respiratory",
        "Obstetric",
        "Burn",
        "General Medical",
    }
)

VALID_ROAD_TYPES = frozenset(
    {"expressway", "arterial", "sub_arterial", "collector", "local"}
)

VALID_WEATHER_CONDITIONS = frozenset(
    {"Clear", "Cloudy", "Light Rain", "Heavy Rain", "Mist/Fog"}
)

VALID_PRIORITIES = frozenset({1, 2, 3})

VALID_ASSESSMENT_CATEGORIES = frozenset(
    {
        "Road accident",
        "Cardiac emergency",
        "Stroke symptoms",
        "Breathing difficulty",
        "Severe bleeding",
        "Burns",
        "Unconsciousness",
        "Other medical emergency",
    }
)

VALID_JOURNEY_STATUSES = (
    "Reported",
    "Dispatched",
    "En Route to Scene",
    "On Scene",
    "Transporting to Hospital",
    "Completed",
    "Cancelled",
)

VALID_ROLES = frozenset({"Dispatcher", "Driver"})


def sanitize_text_field(value: str, field_name: str, max_length: int = 240, allow_empty: bool = True) -> str:
    """Validate and sanitize free-text input by stripping control characters and enforcing length."""
    if value is None:
        if allow_empty:
            return ""
        raise ValidationError(f"{field_name} cannot be empty.")
    if not isinstance(value, str):
        raise ValidationError(f"{field_name} must be text.")
    cleaned = "".join(ch for ch in value if ch >= " " or ch in "\n\t").strip()
    if not allow_empty and not cleaned:
        raise ValidationError(f"{field_name} cannot be empty.")
    if len(cleaned) > max_length:
        raise ValidationError(f"{field_name} exceeds maximum length of {max_length} characters.")
    return cleaned


def validate_finite_number(value: float, name: str, min_val: float, max_val: float) -> float:
    """Validate that value is a finite number within [min_val, max_val]."""
    try:
        num = float(value)
    except (TypeError, ValueError) as exc:
        raise ValidationError(f"{name} must be a valid number.") from exc
    if not math.isfinite(num):
        raise ValidationError(f"{name} must be a finite number.")
    if num < min_val or num > max_val:
        raise ValidationError(f"{name} must be between {min_val} and {max_val}.")
    return num


def validate_bengaluru_coordinates(lat: float, lon: float) -> Tuple[float, float]:
    """Validate latitude and longitude lie within the configured Bengaluru bounding box."""
    bounds = get_settings().bounds
    valid_lat = validate_finite_number(lat, "Latitude", bounds.lat_min, bounds.lat_max)
    valid_lon = validate_finite_number(lon, "Longitude", bounds.lon_min, bounds.lon_max)
    return valid_lat, valid_lon


def validate_priority(priority: int) -> int:
    """Validate emergency priority (1=Critical, 2=High, 3=Standard)."""
    try:
        p = int(priority)
    except (TypeError, ValueError) as exc:
        raise ValidationError("Priority must be an integer (1, 2, or 3).") from exc
    if p not in VALID_PRIORITIES:
        raise ValidationError("Priority must be 1 (Critical), 2 (High), or 3 (Standard).")
    return p


def validate_choice(value: str, allowed: Iterable[str], field_name: str) -> str:
    """Validate that a string belongs to an allow-listed set."""
    if not isinstance(value, str):
        raise ValidationError(f"{field_name} must be a string.")
    cleaned = value.strip()
    allowed_set = set(allowed)
    if cleaned not in allowed_set:
        raise ValidationError(f"Invalid {field_name}: '{cleaned}'. Allowed: {sorted(allowed_set)}")
    return cleaned


def validate_hour_and_day(hour: int, day_of_week: int) -> Tuple[int, int]:
    """Validate hour (0-23) and day_of_week (0=Monday .. 6=Sunday)."""
    h = int(validate_finite_number(hour, "Hour", 0, 23))
    d = int(validate_finite_number(day_of_week, "Day of week", 0, 6))
    return h, d


def validate_upload_file(filename: str, size_bytes: int) -> str:
    """Validate uploaded filename extension and size against security limits."""
    settings = get_settings()
    if not filename or ".." in filename or "/" in filename or "\\" in filename:
        raise ValidationError("Invalid filename.")
    ext = Path(filename).suffix.lower()
    if ext not in settings.allowed_upload_extensions:
        raise ValidationError(
            f"Unsupported file extension '{ext}'. Allowed: {settings.allowed_upload_extensions}"
        )
    max_bytes = settings.max_upload_mb * 1024 * 1024
    if size_bytes <= 0 or size_bytes > max_bytes:
        raise ValidationError(f"File size must be between 1 byte and {settings.max_upload_mb} MB.")
    return Path(filename).name


def validate_safe_subpath(base_dir: Path, target_path: Path) -> Path:
    """Ensure target_path resolves strictly inside base_dir (prevents path traversal)."""
    resolved_base = base_dir.resolve()
    resolved_target = target_path.resolve()
    if resolved_base != resolved_target and resolved_base not in resolved_target.parents:
        raise ValidationError("Access denied: path escapes allowed directory.")
    return resolved_target
