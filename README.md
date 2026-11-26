# AI-Powered Emergency Mobility & Intelligent Ambulance Dispatch System — Bengaluru

> **Research & Simulation Prototype Disclaimer:** This application is an engineering and data science simulation prototype for Bengaluru emergency mobility analysis. It uses **synthetic/simulated** traffic, demand, fleet, and hospital capacity data and is **not** clinically validated or connected to official emergency dispatch (108/112) systems.

---

## Project Overview & Problem Statement

Bengaluru's arterial corridors (Outer Ring Road, Silk Board, Hebbal, KR Puram, Whitefield, Hosur Road) experience severe spatiotemporal congestion spikes during peak hours and monsoon rainfall. Dispatching ambulances solely by straight-line proximity or static shortest distance leads to delayed responses, suboptimal hospital routing, and uneven fleet utilization during multi-incident surges.

This platform integrates:
- **Reproducible ETL & Data Quality Pipeline** covering 8 interconnected Bengaluru datasets across Central, East, North, South, and West zones.
- **Machine Learning Models** for road segment traffic congestion prediction and hourly zone-level emergency demand forecasting, with SHAP explainability.
- **Geospatial Road Network & Routing Engine** (`NetworkX` + `cKDTree` + `Shapely`) supporting **Dijkstra's algorithm** and **A* search** across shortest-distance, fastest-static, and traffic-aware modes, including dynamic road closures.
- **Multi-Criteria Ambulance Dispatch & Hospital Recommendation Engines** preventing double-assignment via Hungarian global optimization (`scipy.optimize.linear_sum_assignment`) and SQLite transactional mission locks.
- **Structured Emergency Assessment & Integrated 12-Step Workflow** (`src/assessment/`, `src/workflow/`) performing non-diagnostic rule-based urgency categorization (incomplete/`Unknown` caller details never delay dispatch).
- **Top-Three Route Optimization & Ambulance Driver Assistance** (`pages/driver_assistance.py`) with manual start/destination entry (landmark search, manual coordinates, or Bengaluru map clicks — no browser GPS) and up to 3 valid traffic-aware routes (never inventing routes when closures restrict paths).
- **Public Role Identification Landing Page** (`Continue as Dispatcher` / `Continue as Driver`) with no login, registration, passwords, or personal data collection (explicitly for demonstration purposes only, not secure access control).
- **10-Page Interactive Streamlit Dashboard** powered by Folium and Plotly, with optional local-only Ollama explanation support (zero paid APIs).

---

## Key Features & Modules

| Module | Path | Purpose |
| :--- | :--- | :--- |
| Config & Validation | `configs/settings.py`, `src/utils/validators.py` | Env-backed settings, Bengaluru coordinate bounds, input sanitization |
| Data Ingestion & ETL | `src/data_ingestion/`, `src/data_processing/` | Synthetic Bengaluru dataset generator, cleaning, quality JSON report |
| Persistence | `database/schema.py` | SQLAlchemy ORM, mission transactions, parameterized queries (`emergency_mobility.db`) |
| Emergency Assessment & Workflow | `src/assessment/`, `src/workflow/` | Rule-based non-diagnostic categorization + integrated 12-step dispatch workflow |
| Geospatial & Routing | `src/route_optimization/` | 141-node / 294-edge Bengaluru graph, Dijkstra, A*, Top-3 valid routes, Folium maps |
| ML Models | `src/traffic_prediction/`, `src/demand_forecasting/` | Multi-model training, chronological holdout evaluation, SHAP values |
| Optimization | `src/dispatch_optimization/`, `src/hospital_recommendation/` | Multi-criteria ambulance ranking, Hungarian matching, hospital service matching |
| Simulation & Explainer | `src/simulation/`, `src/evaluation/` | Stress-test simulator + optional local Ollama grounded explainer |
| Dashboard | `app.py`, `pages/*.py` | Public 2-role landing page (`Dispatcher` / `Driver`) + 10-page Streamlit UI |

---

## Technology Stack

- **Data Science & ML**: Python 3.12, Pandas, NumPy, Scikit-learn, XGBoost, SciPy, SHAP
- **Geospatial & Mapping**: NetworkX, Shapely, Folium, `streamlit-folium`
- **Dashboard & Visualization**: Streamlit, Plotly
- **Storage & Engineering**: SQLite, SQLAlchemy, Pydantic, Pytest, Docker

---

## Measured Model & Simulation Results (Synthetic Data)

- **Traffic Congestion Prediction** (5,200 held-out test rows): **Gradient Boosting** achieved `MAE = 0.0441`, `RMSE = 0.0556`, `R² = 0.7853`, and `81.17%` congestion-tier accuracy (`2.20 km/h` speed MAE).
- **Emergency Demand Forecasting** (2,140 held-out zone-hour rows): **Time-Series Lag Ridge** achieved `MAE = 1.4476`, `RMSE = 1.8444`, `R² = 0.2462` against Poisson-distributed hourly demand.
- **Reference Evening Monsoon Simulation** (18 simultaneous incidents, Light Rain, 85% fleet): Optimized dispatch reduced simulated average response time from `28.15 min` (baseline) to `16.69 min` (`-40.71%`), and P90 response from `60.31 min` to `26.36 min`.

See [MODEL_EVALUATION.md](MODEL_EVALUATION.md) for full comparisons and metric limitations.

---

## Installation & Execution

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Optional: configure environment variables
cp .env.example .env

# 3. Generate & clean datasets + populate SQLite DB
python -c "from src.data_processing.etl_pipeline import run_etl_pipeline; run_etl_pipeline()"

# 4. Run full test suite (32 unit, integration, ML, simulation, security & UI tests)
pytest tests/ -v

# 5. Launch dashboard
streamlit run app.py
```

---

## Documentation Index

- [ARCHITECTURE.md](ARCHITECTURE.md) — System architecture and data flow
- [DATA_DICTIONARY.md](DATA_DICTIONARY.md) — Schema and provenance for all 8 datasets
- [MODEL_EVALUATION.md](MODEL_EVALUATION.md) — Held-out ML metrics, SHAP drivers, and simulation benchmarks
- [SECURITY.md](SECURITY.md) — Input validation, SQL parameterization, and secret hygiene
- [DEPLOYMENT.md](DEPLOYMENT.md) — Local and Docker setup instructions

---

## Limitations & Future Improvements

- **Synthetic Telemetry**: Traffic, weather, incidents, and hospital bed availability are simulated; integrating verified Bengaluru Traffic Police / BMTC / live hospital APIs is required before operational evaluation.
- **Road Graph Granularity**: Uses a curated 141-node Bengaluru arterial/local graph; enabling `USE_OSMNX_LIVE=true` with full street-level OSM extracts can increase turn-by-turn precision.
- **Continuous Discrete-Event Simulation**: Current scenario simulator models simultaneous incident waves; a continuous-time queueing simulator (`SimPy`) is a natural next step.
