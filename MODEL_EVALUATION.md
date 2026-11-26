# Model Evaluation & Simulation Benchmark Report

> **Important Transparency Notice:** All machine learning metrics and simulation benchmarks below were measured on **synthetic Bengaluru datasets** (`data/synthetic/`, `data/processed/`) using chronological 80/20 splits and reproducible seeds (`RANDOM_SEED=42`). They demonstrate model behavior in simulation and **do not** represent real-world clinical or operational performance.

---

## 1. Traffic Congestion Prediction (`src/traffic_prediction/trainer.py`)

- **Dataset**: 26,000 synthetic hourly road segment observations across 294 Bengaluru segments (train: 20,800 rows; chronological test: 5,200 rows).
- **Target**: Continuous `congestion_level` in `[0.01, 0.99]`, plus derived speed (`km/h`) and 4-class congestion tier (`Low`, `Moderate`, `High`, `Severe`).

| Model | MAE | RMSE | R² | Tier Accuracy | Tier Macro-F1 | Speed MAE (km/h) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Gradient Boosting (Selected)** | **0.0441** | **0.0556** | **0.7853** | **0.8117** | **0.7214** | 2.20 |
| XGBoost | 0.0441 | 0.0556 | 0.7851 | 0.8098 | 0.6836 | **2.19** |
| Random Forest | 0.0472 | 0.0594 | 0.7543 | 0.7967 | 0.5385 | 2.27 |
| Linear Regression | 0.0470 | 0.0595 | 0.7541 | 0.7983 | 0.5989 | 2.28 |

- **Top SHAP Drivers (`mean |SHAP|`)**: `base_congestion` (0.0311), `hour` (0.0252), `nearby_incident` (0.0181), `zone_North` (0.0163), `weather_severity_score` (0.0153), `precipitation_mm` (0.0118).
- **Metric Limitations**: MAE/RMSE weight small deviations uniformly across off-peak and peak hours; tier macro-F1 drops slightly on rare `Severe` boundary cases. Real-world deployment requires live loop-detector or probe-GPS calibration.

---

## 2. Emergency Demand Forecasting (`src/demand_forecasting/forecaster.py`)

- **Dataset**: 10,800 hourly zone records (90 days × 24 hours × 5 Bengaluru zones). After computing leak-free 24h lags: train 8,540 rows; chronological test 2,140 rows.
- **Target**: Hourly emergency `incident_count` per zone.

| Model | MAE (calls/hr) | RMSE (calls/hr) | R² | sMAPE (%) |
| :--- | :---: | :---: | :---: | :---: |
| **Time-Series Lag Ridge (Selected)** | **1.4476** | **1.8444** | **0.2462** | 49.96 |
| Historical Average Baseline | 1.4495 | 1.8483 | 0.2430 | **49.91** |
| Random Forest | 1.4501 | 1.8520 | 0.2399 | 50.00 |
| XGBoost | 1.4573 | 1.8611 | 0.2325 | 50.14 |

- **Interpretation & Limitations**: Hourly zone-level emergency arrivals follow low-rate Poisson stochasticity (`mean ≈ 3.37 calls/hr`, irreducible variance `≈ 3.37`). Consequently, deterministic hourly point forecasts naturally plateau near `R² ≈ 0.25` and `MAE ≈ 1.45` calls/hr across all models, while reliably capturing diurnal curves, evening peaks (`hour`, `hour_sin`, `is_evening_peak`), and monsoon weather uplift (`weather_severity_score`). For fleet staffing, prediction intervals or 4-hour rolling windows are more actionable than single-hour point estimates.

---

## 3. Route & Scenario Simulation Benchmarks (`src/simulation/scenario_engine.py`)

- **Reference Scenario (`Evening Monsoon Reference`, seed=42)**: 18 simultaneous incidents at 18:00 during Light Rain (`1.15×` traffic multiplier, `85%` fleet availability).
- **Baseline**: FIFO order + nearest Haversine ambulance + Dijkstra shortest-distance path.
- **Optimized**: Priority-ordered (`P1 > P2 > P3`) global Hungarian allocation (`linear_sum_assignment`) + A* traffic-aware routing.

| Metric (SIMULATED) | Baseline | Optimized | Delta |
| :--- | :---: | :---: | :---: |
| Average Response Time | 28.15 min | 16.69 min | -11.46 min (-40.71%) |
| P90 Response Time | 60.31 min | 26.36 min | -33.95 min |
| 12-Minute SLA Attainment | 44.4% | 50.0% | +5.6 pp |
| Fleet Utilization | — | 66.7% | 0 unserved |

- **Simulation Limitations**: Simultaneous wave stress tests amplify greedy FIFO failures (distant ambulances forced onto later incidents); real dispatch operates continuously as units clear missions, so real-world time savings will vary with call arrival inter-arrival times and live traffic feeds.
