"""SQLAlchemy database models and parameterized persistence layer."""

from __future__ import annotations

from contextlib import contextmanager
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
