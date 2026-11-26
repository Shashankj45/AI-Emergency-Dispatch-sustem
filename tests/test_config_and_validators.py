"""Phase 1 tests: configuration, geospatial helpers, validators, and database schema."""

from __future__ import annotations

from pathlib import Path
import pytest

from configs.settings import get_settings
from database.schema import init_database, query_table
from src.utils.geo import classify_bengaluru_zone, haversine_km
from src.utils.validators import (
    ValidationError,
    validate_bengaluru_coordinates,
    validate_hour_and_day,
    validate_priority,
    validate_safe_subpath,
    validate_upload_file,
)


def test_settings_loaded() -> None:
    settings = get_settings()
    assert settings.center_lat == pytest.approx(12.9716, abs=1e-4)
    assert settings.center_lon == pytest.approx(77.5946, abs=1e-4)
    assert set(settings.zones) == {"Central", "East", "North", "South", "West"}


def test_coordinate_validation_bounds() -> None:
    lat, lon = validate_bengaluru_coordinates(12.9716, 77.5946)
    assert lat == pytest.approx(12.9716)
    assert lon == pytest.approx(77.5946)

    with pytest.raises(ValidationError):
        validate_bengaluru_coordinates(28.6139, 77.2090)  # Delhi coordinates rejected

    with pytest.raises(ValidationError):
        validate_bengaluru_coordinates(float("nan"), 77.5946)


def test_zone_classification_and_haversine() -> None:
    assert classify_bengaluru_zone(12.9716, 77.5946) == "Central"
    assert classify_bengaluru_zone(12.9698, 77.7499) == "East"     # Whitefield
    assert classify_bengaluru_zone(13.0900, 77.5960) == "North"    # Yelahanka
    assert classify_bengaluru_zone(12.8452, 77.6602) == "South"    # Electronic City
    assert classify_bengaluru_zone(12.9982, 77.5150) == "West"     # Peenya / Rajajinagar

    dist = haversine_km(12.9716, 77.5946, 12.9698, 77.7499)
    assert 15.0 < dist < 19.0


def test_validators_reject_invalid_inputs() -> None:
    assert validate_priority(1) == 1
    with pytest.raises(ValidationError):
        validate_priority(5)

    assert validate_hour_and_day(18, 4) == (18, 4)
    with pytest.raises(ValidationError):
        validate_hour_and_day(25, 0)

    assert validate_upload_file("incidents.csv", 1024) == "incidents.csv"
    with pytest.raises(ValidationError):
        validate_upload_file("../evil.csv", 1024)
    with pytest.raises(ValidationError):
        validate_upload_file("script.exe", 1024)


def test_path_traversal_guard(tmp_path: Path) -> None:
    safe_file = tmp_path / "data" / "test.csv"
    assert validate_safe_subpath(tmp_path, safe_file) == safe_file.resolve()

    with pytest.raises(ValidationError):
        validate_safe_subpath(tmp_path / "data", tmp_path / "outside.csv")


def test_database_rejects_unlisted_table(tmp_path: Path) -> None:
    db_url = f"sqlite:///{(tmp_path / 'test.db').as_posix()}"
    init_database(db_url)
    with pytest.raises(ValueError):
        query_table("users; DROP TABLE hospitals; --", database_url=db_url)
