# System Architecture

## 1. High-Level Overview

The **AI-Powered Emergency Mobility & Intelligent Ambulance Dispatch System — Bengaluru** is a modular, locally runnable decision-support and simulation platform organized into clear data, ML, geospatial optimization, simulation, persistence, and presentation layers.

```mermaid
flowchart TD
    Config["configs/settings.py + config.yaml + .env"] --> ETL["src/data_processing/etl_pipeline.py"]
    Gen["src/data_ingestion/bengaluru_data_generator.py"] --> ETL
    ETL --> Quality["src/data_processing/data_quality.py + reports/data_quality_report.json"]
    ETL --> Processed["data/processed/*.parquet & *.csv"]
    ETL --> DB["database/schema.py (SQLite / SQLAlchemy)"]

    Processed --> Feat["src/feature_engineering/features.py"]
    Feat --> TrafficML["src/traffic_prediction/trainer.py (LR, RF, GB, XGB + SHAP)"]
    Feat --> DemandML["src/demand_forecasting/forecaster.py (Baseline, Ridge, RF, XGB + SHAP)"]

    Processed --> Graph["src/route_optimization/road_network.py (NetworkX + cKDTree + Shapely)"]
    TrafficML --> Graph
    Graph --> Router["src/route_optimization/routing_engine.py (Dijkstra & A*)"]
    Router --> Dispatch["src/dispatch_optimization/allocator.py (Multi-Criteria + Hungarian)"]
    Router --> Hospital["src/hospital_recommendation/recommender.py (Services + Sim Capacity)"]
    Assess["src/assessment/emergency_assessor.py (Rule-Based Triage)"] --> Workflow["src/workflow/emergency_workflow.py (12-Step Mission Flow)"]
    Dispatch --> Workflow
    Router --> Workflow
    Hospital --> Workflow
    Workflow --> DB

    TrafficML --> UI["app.py + pages/*.py (Public Dispatcher/Driver Roles + 10-Page Streamlit UI)"]
    DemandML --> UI
    Dispatch --> UI
    Hospital --> UI
    Sim --> UI
    DB --> UI
```

## 2. Core Design Decisions

1. **Zero External Paid Dependencies**: Runs locally on Python 3.12 with SQLite/SQLAlchemy, NetworkX, Scikit-learn, XGBoost, SHAP, Folium, Plotly, and Streamlit. `USE_OSMNX_LIVE` and `OLLAMA_ENABLED` default to `false` with deterministic local fallbacks.
2. **Graph-Based Routing over Straight-Line Distance**: Every ambulance, hospital, and incident coordinate is validated against the Bengaluru bounding box (`12.80–13.16 N, 77.44–77.79 E`) and snapped via `scipy.spatial.cKDTree` onto the 141-node, 294-edge Bengaluru road graph. Both Dijkstra's algorithm and A* (with an admissible Haversine travel-time heuristic) operate over dynamic traffic-adjusted edge weights and respect road closures.
3. **Global Multi-Incident Optimization**: Simultaneous multi-incident allocation uses `scipy.optimize.linear_sum_assignment` (Hungarian matching) ordered by emergency priority (`P1 > P2 > P3`) to prevent double-assigning an ambulance.
4. **Strict Data & Simulation Transparency**: Synthetic traffic, simulated hospital bed counts, and simulated scenario outcomes carry explicit source flags (`data_source`, `capacity_source`, `is_simulation`) and UI disclaimers.
