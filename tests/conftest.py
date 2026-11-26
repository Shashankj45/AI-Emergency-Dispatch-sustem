"""
Shared pytest fixtures for the AI-Powered Emergency Mobility test suite.

These fixtures cache expensive setup (data loading, model loading, road network)
so individual test modules do not rebuild them from scratch.
"""
import pytest
import pandas as pd
import numpy as np
import sys
import os

# ---------------------------------------------------------------------------
# Ensure src/ is importable from every test
# ---------------------------------------------------------------------------
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


# ---------------------------------------------------------------------------
# Dataset fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(scope="session")
def datasets():
    """Return the full processed dataset dict (cached for the whole session)."""
    from src.ui.shared import get_cached_datasets
    return get_cached_datasets()


@pytest.fixture(scope="session")
def traffic_df(datasets):
    """Return the traffic observations DataFrame."""
    return datasets["traffic"]


@pytest.fixture(scope="session")
def hospitals_df(datasets):
    """Return the hospitals DataFrame."""
    return datasets["hospitals"]


@pytest.fixture(scope="session")
def ambulances_df(datasets):
    """Return the ambulances DataFrame."""
    return datasets["ambulances"]


@pytest.fixture(scope="session")
def incidents_df(datasets):
    """Return the emergency incidents DataFrame."""
    return datasets["incidents"]


@pytest.fixture(scope="session")
def demand_df(datasets):
    """Return the historical demand DataFrame."""
    return datasets["demand"]


@pytest.fixture(scope="session")
def road_nodes_df(datasets):
    return datasets["road_nodes"]


@pytest.fixture(scope="session")
def road_edges_df(datasets):
    return datasets["road_edges"]


# ---------------------------------------------------------------------------
# Road-network fixture
# ---------------------------------------------------------------------------

@pytest.fixture(scope="session")
def road_network(road_nodes_df, road_edges_df):
    """Build and return a fully-connected BengaluruRoadNetwork (session-scoped)."""
    from src.route_optimization.road_network import BengaluruRoadNetwork
    rn = BengaluruRoadNetwork()
    rn.build_from_dataframes(road_nodes_df, road_edges_df)
    return rn


# ---------------------------------------------------------------------------
# ML-model fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(scope="session")
def traffic_model_bundle():
    """Load and return the traffic model bundle (cached)."""
    import joblib
    path = os.path.join(ROOT, "models", "traffic_model_bundle.joblib")
    return joblib.load(path)


@pytest.fixture(scope="session")
def demand_model_bundle():
    """Load and return the demand model bundle (cached)."""
    import joblib
    path = os.path.join(ROOT, "models", "demand_model_bundle.joblib")
    return joblib.load(path)


# ---------------------------------------------------------------------------
# Minimal synthetic incident fixture
# ---------------------------------------------------------------------------

@pytest.fixture
def sample_incident():
    """Return a minimal valid incident dict for dispatch/routing tests."""
    return {
        "incident_id": "TEST-001",
        "latitude": 12.9716,
        "longitude": 77.5946,
        "emergency_type": "Cardiac Arrest",
        "severity": "Critical",
        "priority": 1,
    }


@pytest.fixture
def sample_ambulances():
    """Return a small list of ambulance dicts for unit tests."""
    return [
        {
            "ambulance_id": "AMB-001",
            "latitude": 12.9800,
            "longitude": 77.5900,
            "status": "available",
            "vehicle_type": "ALS",
            "current_assignments": 0,
        },
        {
            "ambulance_id": "AMB-002",
            "latitude": 12.9600,
            "longitude": 77.6100,
            "status": "available",
            "vehicle_type": "BLS",
            "current_assignments": 0,
        },
        {
            "ambulance_id": "AMB-003",
            "latitude": 12.9900,
            "longitude": 77.5700,
            "status": "busy",
            "vehicle_type": "ALS",
            "current_assignments": 1,
        },
    ]
