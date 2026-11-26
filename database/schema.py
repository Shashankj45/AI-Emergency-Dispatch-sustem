"""SQLAlchemy database models and parameterized persistence layer."""

from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Any, Dict, Iterator, List, Optional

import pandas as pd
from sqlalchemy import (
    Boolean,
    Column,
    Float,
    Integer,
    String,
    Text,
    create_engine,
    select,
    text,
)
from sqlalchemy.engine import Engine
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

from configs.settings import get_settings
from src.utils.logger import get_logger

logger = get_logger(__name__)


class Base(DeclarativeBase):
    """Base declarative class for SQLAlchemy ORM tables."""


class RoadNode(Base):
    __tablename__ = "road_nodes"

    node_id = Column(String(32), primary_key=True)
    name = Column(String(128), nullable=False)
    zone = Column(String(32), nullable=False, index=True)
    lat = Column(Float, nullable=False)
    lon = Column(Float, nullable=False)
    is_major_junction = Column(Boolean, default=False, nullable=False)
    data_source = Column(String(64), nullable=False)


class RoadEdge(Base):
    __tablename__ = "road_edges"

    edge_id = Column(String(48), primary_key=True)
    source_node = Column(String(32), nullable=False, index=True)
    target_node = Column(String(32), nullable=False, index=True)
    road_name = Column(String(128), nullable=False)
    road_type = Column(String(32), nullable=False)
    zone = Column(String(32), nullable=False, index=True)
    length_km = Column(Float, nullable=False)
    lanes = Column(Integer, nullable=False)
    speed_limit_kmph = Column(Float, nullable=False)
    base_congestion = Column(Float, nullable=False)
    is_oneway = Column(Boolean, default=False, nullable=False)
    data_source = Column(String(64), nullable=False)


class Hospital(Base):
    __tablename__ = "hospitals"

    hospital_id = Column(String(32), primary_key=True)
    name = Column(String(160), nullable=False)
    zone = Column(String(32), nullable=False, index=True)
    area = Column(String(96), nullable=False)
    lat = Column(Float, nullable=False)
    lon = Column(Float, nullable=False)
    nearest_node_id = Column(String(32), nullable=False)
    hospital_type = Column(String(48), nullable=False)
    trauma_level = Column(Integer, nullable=False)
    has_cardiac = Column(Boolean, nullable=False)
    has_stroke = Column(Boolean, nullable=False)
    has_burn = Column(Boolean, nullable=False)
    has_maternity = Column(Boolean, nullable=False)
    total_er_beds = Column(Integer, nullable=False)
    simulated_available_er_beds = Column(Integer, nullable=False)
    total_icu_beds = Column(Integer, nullable=False)
    simulated_available_icu_beds = Column(Integer, nullable=False)
    capacity_source = Column(String(64), nullable=False)


class Ambulance(Base):
    __tablename__ = "ambulances"

    ambulance_id = Column(String(32), primary_key=True)
    call_sign = Column(String(32), nullable=False)
    unit_type = Column(String(32), nullable=False)
    zone = Column(String(32), nullable=False, index=True)
    base_station = Column(String(128), nullable=False)
    lat = Column(Float, nullable=False)
    lon = Column(Float, nullable=False)
    nearest_node_id = Column(String(32), nullable=False)
    status = Column(String(32), nullable=False, index=True)
    assigned_incident_id = Column(String(32), nullable=True)
    shift_hours_elapsed = Column(Float, nullable=False)
    missions_completed_today = Column(Integer, nullable=False)
    equipment_score = Column(Float, nullable=False)
    data_source = Column(String(64), nullable=False)


class EmergencyIncident(Base):
    __tablename__ = "emergency_incidents"

    incident_id = Column(String(32), primary_key=True)
    timestamp = Column(String(32), nullable=False, index=True)
    zone = Column(String(32), nullable=False, index=True)
    area = Column(String(96), nullable=False)
    lat = Column(Float, nullable=False)
    lon = Column(Float, nullable=False)
    nearest_node_id = Column(String(32), nullable=False)
    emergency_type = Column(String(48), nullable=False)
    priority = Column(Integer, nullable=False, index=True)
    severity_score = Column(Float, nullable=False)
    weather_condition = Column(String(32), nullable=False)
    status = Column(String(32), nullable=False)
    data_source = Column(String(64), nullable=False)


class DispatchLog(Base):
    __tablename__ = "dispatch_logs"

    id = Column(Integer, primary_key=True, autoincrement=True)
    created_at = Column(String(32), nullable=False)
    incident_id = Column(String(32), nullable=False, index=True)
    ambulance_id = Column(String(32), nullable=False)
    hospital_id = Column(String(32), nullable=True)
    estimated_travel_min = Column(Float, nullable=False)
    estimated_distance_km = Column(Float, nullable=False)
    dispatch_score = Column(Float, nullable=False)
    rationale = Column(Text, nullable=False)
    is_simulation = Column(Boolean, default=True, nullable=False)


class EmergencyMission(Base):
    """End-to-end mission record linking incident, assessment, dispatch, routing, hospital, and status."""

    __tablename__ = "emergency_missions"

    mission_id = Column(String(36), primary_key=True)
    incident_id = Column(String(36), nullable=False, index=True)
    created_at = Column(String(32), nullable=False)
    updated_at = Column(String(32), nullable=False)
    created_by = Column(String(64), nullable=False)

    origin_label = Column(String(128), nullable=True)
    origin_lat = Column(Float, nullable=True)
    origin_lon = Column(Float, nullable=True)
    dest_label = Column(String(128), nullable=False)
    dest_lat = Column(Float, nullable=False)
    dest_lon = Column(Float, nullable=False)

    emergency_category = Column(String(64), nullable=False)
    mapped_emergency_type = Column(String(48), nullable=False)
    priority = Column(Integer, nullable=False, index=True)
    urgency_tier = Column(String(48), nullable=False)
    consciousness_status = Column(String(32), nullable=False, default="Unknown")
    breathing_difficulty = Column(String(32), nullable=False, default="Unknown")
    visible_injuries = Column(String(64), nullable=False, default="Unknown")
    affected_people = Column(String(16), nullable=False, default="Unknown")
    reported_symptoms = Column(Text, nullable=False, default="[]")
    assessment_rules = Column(Text, nullable=False, default="[]")

    assigned_ambulance_id = Column(String(32), nullable=True, index=True)
    recommended_hospital_id = Column(String(32), nullable=True)
    confirmed_hospital_id = Column(String(32), nullable=True)
    hospital_confirmed = Column(Boolean, default=False, nullable=False)
    confirmed_by = Column(String(64), nullable=True)

    selected_route_mode = Column(String(48), nullable=True)
    estimated_distance_km = Column(Float, nullable=True)
    estimated_travel_min = Column(Float, nullable=True)
    journey_status = Column(String(32), nullable=False, default="Reported", index=True)
    notes = Column(Text, nullable=True)
    is_simulation = Column(Boolean, default=True, nullable=False)


def get_engine(database_url: Optional[str] = None) -> Engine:
    """Create SQLAlchemy engine with safe SQLite settings."""
    url = database_url or get_settings().database_url
    connect_args = {"check_same_thread": False} if url.startswith("sqlite") else {}
    return create_engine(url, echo=False, future=True, connect_args=connect_args)


def init_database(database_url: Optional[str] = None) -> Engine:
    """Create all tables if they do not exist."""
    engine = get_engine(database_url)
    Base.metadata.create_all(engine)
    return engine


@contextmanager
def get_session(database_url: Optional[str] = None) -> Iterator[Session]:
    """Provide transactional SQLAlchemy session scope."""
    engine = get_engine(database_url)
    session_factory = sessionmaker(bind=engine, autoflush=False, autocommit=False, future=True)
    session = session_factory()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


def upsert_dataframe(
    df: pd.DataFrame,
    table_name: str,
    database_url: Optional[str] = None,
) -> int:
    """Replace table contents inside a transaction using allow-listed table names."""
    allowed_tables = set(Base.metadata.tables.keys())
    if table_name not in allowed_tables:
        raise ValueError(f"Unsupported table name: {table_name}")

    engine = init_database(database_url)
    with engine.begin() as conn:
        conn.execute(text(f"DELETE FROM {table_name}"))
        df.to_sql(table_name, con=conn, if_exists="append", index=False)
    logger.info("Persisted %d rows into table '%s'.", len(df), table_name)
    return len(df)


def query_table(
    table_name: str,
    zone: Optional[str] = None,
    database_url: Optional[str] = None,
) -> pd.DataFrame:
    """Safely query an allow-listed table with optional parameterized zone filter."""
    allowed_tables = set(Base.metadata.tables.keys())
    if table_name not in allowed_tables:
        raise ValueError(f"Unsupported table name: {table_name}")

    engine = init_database(database_url)
    if zone is not None:
        stmt = text(f"SELECT * FROM {table_name} WHERE zone = :zone")
        return pd.read_sql_query(stmt, con=engine, params={"zone": str(zone)})
    stmt = text(f"SELECT * FROM {table_name}")
    return pd.read_sql_query(stmt, con=engine)


def fetch_dispatch_logs(limit: int = 50, database_url: Optional[str] = None) -> List[Dict[str, Any]]:
    """Fetch recent dispatch log entries via parameterized query."""
    safe_limit = max(1, min(int(limit), 500))
    engine = init_database(database_url)
    stmt = text("SELECT * FROM dispatch_logs ORDER BY id DESC LIMIT :limit")
    df = pd.read_sql_query(stmt, con=engine, params={"limit": safe_limit})
    return df.to_dict(orient="records")


_TERMINAL_STATUSES = frozenset({"Completed", "Cancelled"})


def assign_ambulance_transactional(
    mission_id: str,
    ambulance_id: str,
    origin_label: str,
    origin_lat: float,
    origin_lon: float,
    selected_route_mode: str,
    estimated_distance_km: float,
    estimated_travel_min: float,
    recommended_hospital_id: Optional[str] = None,
    dispatch_score: float = 0.0,
    rationale: str = "",
    database_url: Optional[str] = None,
) -> Dict[str, Any]:
    """Assign an ambulance to a mission inside an atomic transaction, preventing duplicate active assignments."""
    init_database(database_url)
    now_iso = datetime.now(timezone.utc).isoformat()
    with get_session(database_url) as sess:
        mission = sess.execute(
            select(EmergencyMission).where(EmergencyMission.mission_id == mission_id)
        ).scalar_one_or_none()
        if mission is None:
            raise ValueError(f"Mission '{mission_id}' not found.")

        # Check for existing active mission holding the same ambulance
        conflict = sess.execute(
            select(EmergencyMission).where(
                EmergencyMission.assigned_ambulance_id == ambulance_id,
                EmergencyMission.mission_id != mission_id,
                ~EmergencyMission.journey_status.in_(list(_TERMINAL_STATUSES)),
            )
        ).scalar_one_or_none()
        if conflict is not None:
            raise ValueError(
                f"Duplicate assignment blocked: ambulance '{ambulance_id}' is already active on mission '{conflict.mission_id}'."
            )

        amb_row = sess.execute(
            select(Ambulance).where(Ambulance.ambulance_id == ambulance_id)
        ).scalar_one_or_none()
        if amb_row is not None:
            if amb_row.status == "maintenance":
                raise ValueError(f"Ambulance '{ambulance_id}' is currently in maintenance.")
            amb_row.status = "on_mission"
            amb_row.assigned_incident_id = mission.incident_id

        mission.assigned_ambulance_id = ambulance_id
        mission.origin_label = origin_label
        mission.origin_lat = float(origin_lat)
        mission.origin_lon = float(origin_lon)
        mission.selected_route_mode = selected_route_mode
        mission.estimated_distance_km = float(estimated_distance_km)
        mission.estimated_travel_min = float(estimated_travel_min)
        if recommended_hospital_id:
            mission.recommended_hospital_id = recommended_hospital_id
        mission.journey_status = "Dispatched"
        mission.updated_at = now_iso

        sess.add(
            DispatchLog(
                created_at=now_iso,
                incident_id=mission.incident_id,
                ambulance_id=ambulance_id,
                hospital_id=recommended_hospital_id,
                estimated_travel_min=float(estimated_travel_min),
                estimated_distance_km=float(estimated_distance_km),
                dispatch_score=float(dispatch_score),
                rationale=rationale or f"Assigned to mission {mission_id}",
                is_simulation=True,
            )
        )
        return {"mission_id": mission.mission_id, "ambulance_id": ambulance_id, "journey_status": "Dispatched"}


def confirm_mission_hospital_transactional(
    mission_id: str,
    hospital_id: str,
    confirmed_by: str,
    database_url: Optional[str] = None,
) -> Dict[str, Any]:
    """Confirm target hospital for an emergency mission inside a transaction."""
    init_database(database_url)
    now_iso = datetime.now(timezone.utc).isoformat()
    with get_session(database_url) as sess:
        mission = sess.execute(
            select(EmergencyMission).where(EmergencyMission.mission_id == mission_id)
        ).scalar_one_or_none()
        if mission is None:
            raise ValueError(f"Mission '{mission_id}' not found.")
        mission.confirmed_hospital_id = hospital_id
        mission.hospital_confirmed = True
        mission.confirmed_by = confirmed_by
        mission.updated_at = now_iso
        return {
            "mission_id": mission.mission_id,
            "confirmed_hospital_id": hospital_id,
            "hospital_confirmed": True,
            "confirmed_by": confirmed_by,
        }


def update_mission_status_transactional(
    mission_id: str,
    new_status: str,
    notes: Optional[str] = None,
    database_url: Optional[str] = None,
) -> Dict[str, Any]:
    """Update journey status inside a transaction and release ambulance upon completion/cancellation."""
    from src.utils.validators import VALID_JOURNEY_STATUSES, ValidationError

    if new_status not in VALID_JOURNEY_STATUSES:
        raise ValidationError(f"Invalid journey status '{new_status}'.")
    init_database(database_url)
    now_iso = datetime.now(timezone.utc).isoformat()
    with get_session(database_url) as sess:
        mission = sess.execute(
            select(EmergencyMission).where(EmergencyMission.mission_id == mission_id)
        ).scalar_one_or_none()
        if mission is None:
            raise ValueError(f"Mission '{mission_id}' not found.")
        mission.journey_status = new_status
        mission.updated_at = now_iso
        if notes is not None:
            mission.notes = notes

        if new_status in _TERMINAL_STATUSES and mission.assigned_ambulance_id:
            amb_row = sess.execute(
                select(Ambulance).where(Ambulance.ambulance_id == mission.assigned_ambulance_id)
            ).scalar_one_or_none()
            if amb_row is not None and amb_row.status == "on_mission":
                amb_row.status = "available"
                amb_row.assigned_incident_id = None

        return {
            "mission_id": mission.mission_id,
            "journey_status": new_status,
            "assigned_ambulance_id": mission.assigned_ambulance_id,
        }


def fetch_missions(
    active_only: bool = False,
    limit: int = 50,
    database_url: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """Fetch emergency missions via parameterized query."""
    safe_limit = max(1, min(int(limit), 200))
    engine = init_database(database_url)
    if active_only:
        stmt = text(
            "SELECT * FROM emergency_missions "
            "WHERE journey_status NOT IN ('Completed', 'Cancelled') "
            "ORDER BY updated_at DESC LIMIT :limit"
        )
    else:
        stmt = text("SELECT * FROM emergency_missions ORDER BY updated_at DESC LIMIT :limit")
    df = pd.read_sql_query(stmt, con=engine, params={"limit": safe_limit})
    return df.to_dict(orient="records")
