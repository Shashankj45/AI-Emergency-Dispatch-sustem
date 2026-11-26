"""Centralized configuration management loaded from environment and YAML."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict

import yaml
from dotenv import load_dotenv
from pydantic import BaseModel, Field

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env", override=False)


class GeoBounds(BaseModel):
    lat_min: float = 12.80
    lat_max: float = 13.16
    lon_min: float = 77.44
    lon_max: float = 77.79


class DispatchWeights(BaseModel):
    travel_time: float = 0.45
    congestion_penalty: float = 0.20
    capability_match: float = 0.20
    distance: float = 0.10
    workload_balance: float = 0.05


class HospitalWeights(BaseModel):
    travel_time: float = 0.40
    capability_match: float = 0.30
    simulated_capacity: float = 0.20
    distance: float = 0.10


class AppSettings(BaseModel):
    project_root: Path = PROJECT_ROOT
    app_env: str = Field(default_factory=lambda: os.getenv("APP_ENV", "development"))
    log_level: str = Field(default_factory=lambda: os.getenv("LOG_LEVEL", "INFO"))
    random_seed: int = Field(default_factory=lambda: int(os.getenv("RANDOM_SEED", "42")))
    database_url: str = Field(
        default_factory=lambda: os.getenv(
            "DATABASE_URL", f"sqlite:///{(PROJECT_ROOT / 'database' / 'emergency_mobility.db').as_posix()}"
        )
    )
    data_dir: Path = Field(
        default_factory=lambda: PROJECT_ROOT / os.getenv("DATA_DIR", "data")
    )
    models_dir: Path = Field(
        default_factory=lambda: PROJECT_ROOT / os.getenv("MODELS_DIR", "models")
    )
    reports_dir: Path = Field(
        default_factory=lambda: PROJECT_ROOT / os.getenv("REPORTS_DIR", "reports")
    )
    logs_dir: Path = Field(default_factory=lambda: PROJECT_ROOT / "logs")
    use_osmnx_live: bool = Field(
        default_factory=lambda: os.getenv("USE_OSMNX_LIVE", "false").lower() == "true"
    )
    ollama_enabled: bool = Field(
        default_factory=lambda: os.getenv("OLLAMA_ENABLED", "false").lower() == "true"
    )
    ollama_base_url: str = Field(
        default_factory=lambda: os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    )
    ollama_model: str = Field(
        default_factory=lambda: os.getenv("OLLAMA_MODEL", "llama3.2")
    )
    ollama_timeout_seconds: int = Field(
        default_factory=lambda: int(os.getenv("OLLAMA_TIMEOUT_SECONDS", "10"))
    )

    # YAML-backed domain settings
    project_name: str = "AI-Powered Emergency Mobility & Intelligent Ambulance Dispatch System — Bengaluru"
    simulation_disclaimer: str = (
        "Research and simulation prototype only. Data and outputs are simulated/synthetic "
        "unless connected to verified live sources."
    )
    center_lat: float = 12.9716
    center_lon: float = 77.5946
    bounds: GeoBounds = Field(default_factory=GeoBounds)
    zones: list[str] = Field(default_factory=lambda: ["Central", "East", "North", "South", "West"])
    speed_limits_kmph: Dict[str, float] = Field(
        default_factory=lambda: {
            "expressway": 70.0,
            "arterial": 50.0,
            "sub_arterial": 40.0,
            "collector": 30.0,
            "local": 22.0,
        }
    )
    dispatch_weights: DispatchWeights = Field(default_factory=DispatchWeights)
    hospital_weights: HospitalWeights = Field(default_factory=HospitalWeights)
    max_upload_mb: int = 5
    allowed_upload_extensions: list[str] = Field(default_factory=lambda: [".csv", ".json"])
    max_incidents_per_simulation: int = 100

    def ensure_directories(self) -> None:
        """Create required project directories if missing."""
        for folder in (
            self.data_dir / "raw",
            self.data_dir / "processed",
            self.data_dir / "synthetic",
            self.models_dir,
            self.reports_dir,
            self.logs_dir,
            self.project_root / "database",
        ):
            folder.mkdir(parents=True, exist_ok=True)


def _load_yaml_config(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}
    return data if isinstance(data, dict) else {}


@lru_cache(maxsize=1)
def get_settings() -> AppSettings:
    """Return cached application settings combining env vars and config.yaml."""
    raw = _load_yaml_config(PROJECT_ROOT / "configs" / "config.yaml")
    geo = raw.get("geography", {})
    road = raw.get("road_network", {})
    sec = raw.get("security", {})
    proj = raw.get("project", {})

    settings = AppSettings(
        project_name=proj.get("name", AppSettings.model_fields["project_name"].default),
        simulation_disclaimer=proj.get(
            "simulation_disclaimer", AppSettings.model_fields["simulation_disclaimer"].default
        ),
        center_lat=float(geo.get("center_lat", 12.9716)),
        center_lon=float(geo.get("center_lon", 77.5946)),
        bounds=GeoBounds(**geo.get("bounds", {})),
        zones=list(geo.get("zones", ["Central", "East", "North", "South", "West"])),
        speed_limits_kmph=dict(
            road.get(
                "speed_limits_kmph",
                {
                    "expressway": 70.0,
                    "arterial": 50.0,
                    "sub_arterial": 40.0,
                    "collector": 30.0,
                    "local": 22.0,
                },
            )
        ),
        dispatch_weights=DispatchWeights(**raw.get("dispatch_weights", {})),
        hospital_weights=HospitalWeights(**raw.get("hospital_weights", {})),
        max_upload_mb=int(sec.get("max_upload_mb", 5)),
        allowed_upload_extensions=list(sec.get("allowed_upload_extensions", [".csv", ".json"])),
        max_incidents_per_simulation=int(sec.get("max_incidents_per_simulation", 100)),
    )
    settings.ensure_directories()
    return settings
