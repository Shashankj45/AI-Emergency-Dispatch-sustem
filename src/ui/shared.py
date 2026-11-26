"""Shared Streamlit caching, styling, and artifact loaders."""

from __future__ import annotations

import json
from typing import Any, Dict

import pandas as pd
import streamlit as st

from configs.settings import get_settings
from src.data_processing.etl_pipeline import load_processed_datasets
from src.demand_forecasting.forecaster import DemandForecaster, train_and_evaluate_demand_models
from src.route_optimization.road_network import BengaluruRoadNetwork
from src.traffic_prediction.trainer import TrafficPredictor, train_and_evaluate_traffic_models


def apply_custom_theme() -> None:
    """Apply clean, theme-adaptive layout and banner styles."""
    st.markdown(
        """
        <style>
        .block-container { padding-top: 1.5rem; padding-bottom: 2rem; }
        .sim-banner {
            background-color: rgba(217, 119, 6, 0.10);
            border: 1px solid rgba(217, 119, 6, 0.25);
            border-left: 3px solid #d97706;
            padding: 0.6rem 0.95rem;
            border-radius: 4px;
            margin-bottom: 1rem;
            font-size: 0.875rem;
            line-height: 1.45;
        }
        .context-strip {
            background-color: rgba(100, 116, 139, 0.08);
            border: 1px solid rgba(100, 116, 139, 0.20);
            border-left: 3px solid #2563eb;
            padding: 0.75rem 1rem;
            border-radius: 4px;
            margin-bottom: 0.9rem;
            font-size: 0.9rem;
            line-height: 1.5;
        }
        .role-card {
            background-color: rgba(100, 116, 139, 0.08);
            border: 1px solid rgba(100, 116, 139, 0.25);
            border-top: 3px solid #2563eb;
            padding: 1.15rem 1.25rem;
            border-radius: 6px;
            min-height: 165px;
            margin-bottom: 0.6rem;
        }
        .role-card.driver {
            border-top-color: #059669;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_simulation_banner(extra: str = "") -> None:
    """Display transparent research/simulation prototype notice."""
    settings = get_settings()
    msg = settings.simulation_disclaimer
    if extra:
        msg = f"{msg} {extra}"
    st.markdown(f'<div class="sim-banner"><strong>Simulation Prototype Notice:</strong> {msg}</div>', unsafe_allow_html=True)


@st.cache_data(show_spinner="Loading Bengaluru emergency mobility datasets...")
def get_cached_datasets() -> Dict[str, pd.DataFrame]:
    """Load processed datasets (auto-runs ETL if missing)."""
    return load_processed_datasets(auto_build=True)


def get_road_network() -> BengaluruRoadNetwork:
    """Construct a fresh BengaluruRoadNetwork instance (fast in-memory graph)."""
    ds = get_cached_datasets()
    return BengaluruRoadNetwork(ds["road_nodes"], ds["road_edges"])


@st.cache_resource(show_spinner="Loading traffic congestion prediction model...")
def get_traffic_bundle() -> Dict[str, Any]:
    """Load or train traffic model bundle once per server process."""
    settings = get_settings()
    path = settings.models_dir / "traffic_model_bundle.joblib"
    if path.exists():
        import joblib

        return joblib.load(path)
    ds = get_cached_datasets()
    return train_and_evaluate_traffic_models(ds["traffic_observations"], save_artifacts=True)


@st.cache_resource(show_spinner="Loading emergency demand forecasting model...")
def get_demand_bundle() -> Dict[str, Any]:
    """Load or train demand model bundle once per server process."""
    settings = get_settings()
    path = settings.models_dir / "demand_model_bundle.joblib"
    if path.exists():
        import joblib

        return joblib.load(path)
    ds = get_cached_datasets()
    return train_and_evaluate_demand_models(ds["historical_demand"], save_artifacts=True)


def get_traffic_predictor() -> TrafficPredictor:
    return TrafficPredictor(get_traffic_bundle())


def get_demand_forecaster() -> DemandForecaster:
    return DemandForecaster(get_demand_bundle())


def load_quality_report() -> Dict[str, Any]:
    path = get_settings().reports_dir / "data_quality_report.json"
    if not path.exists():
        get_cached_datasets()
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {}
