# Data Dictionary

> **Transparency Notice:** All datasets in `data/synthetic/` and `data/processed/` are synthetic/simulated datasets modeled around real Bengaluru geographic zones, arterial corridors, and public hospital locations for research and simulation purposes only.

## 1. `road_nodes` (141 rows)
| Column | Type | Description |
| :--- | :--- | :--- |
| `node_id` | string | Unique node identifier (`N_CTR_01`, `N_EST_04`, `N_LOC_001`, etc.) |
| `name` | string | Bengaluru junction or local sector name |
| `zone` | string | Bengaluru zone (`Central`, `East`, `North`, `South`, `West`) |
| `lat` | float | WGS84 latitude within `[12.80, 13.16]` |
| `lon` | float | WGS84 longitude within `[77.44, 77.79]` |
| `is_major_junction` | bool | Whether node is a primary arterial landmark |
| `data_source` | string | Provenance marker (`synthetic_bengaluru_landmark_graph`) |

## 2. `road_edges` (294 rows)
| Column | Type | Description |
| :--- | :--- | :--- |
| `edge_id` | string | Unique road segment ID (`E_0001`..) |
| `source_node` / `target_node` | string | Endpoint `node_id` references |
| `road_name` | string | Corridor/street name (e.g., `Outer Ring Rd (Agara-Silk Board)`) |
| `road_type` | string | Road hierarchy (`expressway`, `arterial`, `sub_arterial`, `collector`, `local`) |
| `zone` | string | Midpoint Bengaluru zone |
| `length_km` | float | Tortuosity-adjusted segment length in km |
| `lanes` | int | Lane count (`2`–`6`) |
| `speed_limit_kmph` | float | Free-flow speed cap by road hierarchy (`22`–`70` km/h) |
| `base_congestion` | float | Baseline congestion factor `[0.05, 0.99]` |
| `is_oneway` | bool | Directional flag |
| `data_source` | string | Provenance marker |

## 3. `hospitals` (20 rows)
| Column | Type | Description |
| :--- | :--- | :--- |
| `hospital_id` | string | Unique hospital identifier (`H_01`..`H_20`) |
| `name` | string | Bengaluru hospital name |
| `zone` / `area` | string | Bengaluru zone and neighborhood |
| `lat` / `lon` | float | Approximate public WGS84 coordinates |
| `nearest_node_id` | string | Snapped road graph node |
| `hospital_type` | string | Public, Charitable, Teaching, or Private category |
| `trauma_level` | int | Trauma capability tier (`1` = highest, `2` = secondary) |
| `has_cardiac`, `has_stroke`, `has_burn`, `has_maternity` | bool | Specialty capability flags |
| `total_er_beds`, `simulated_available_er_beds` | int | Total and **simulated** available ER beds |
| `total_icu_beds`, `simulated_available_icu_beds` | int | Total and **simulated** available ICU beds |
| `capacity_source` | string | Explicitly marked `simulated_hospital_capacity` |

## 4. `ambulances` (32 rows)
| Column | Type | Description |
| :--- | :--- | :--- |
| `ambulance_id` | string | Unique fleet unit ID (`AMB_01`..`AMB_32`) |
| `call_sign` | string | Simulated Karnataka registration call sign |
| `unit_type` | string | `Cardiac-ICU`, `ALS`, or `BLS` |
| `zone` / `base_station` | string | Bengaluru zone and standby station |
| `lat` / `lon` | float | Unit WGS84 coordinates |
| `nearest_node_id` | string | Snapped road graph node |
| `status` | string | `available`, `on_mission`, or `maintenance` |
| `assigned_incident_id` | string | Active incident reference when `on_mission` |
| `shift_hours_elapsed` | float | Simulated crew shift hours (`0`–`24`) |
| `missions_completed_today` | int | Simulated daily mission count |
| `equipment_score` | float | Clinical equipment readiness score (`0.72`–`0.96`) |
| `data_source` | string | `synthetic_fleet_registry` |

## 5. `traffic_observations` (26,000 rows)
| Column | Type | Description |
| :--- | :--- | :--- |
| `observation_id` | string | Unique observation ID |
| `timestamp` | string | Hourly timestamp across 14-day recent window |
| `edge_id`, `road_type`, `zone`, `length_km`, `lanes`, `speed_limit_kmph`, `base_congestion` | mixed | Joined segment attributes |
| `hour`, `day_of_week`, `is_weekend` | int | Temporal features |
| `weather_condition`, `precipitation_mm`, `visibility_km` | mixed | Simulated weather features |
| `nearby_incident` | int | Binary indicator (`0`/`1`) of nearby incident disruption |
| `congestion_level` | float | Target continuous congestion `[0.01, 0.99]` |
| `congestion_category` | string | `Low`, `Moderate`, `High`, or `Severe` |
| `observed_speed_kmph` | float | Simulated observed speed (km/h) |
| `travel_time_min` | float | Segment travel time in minutes |
| `data_source` | string | `synthetic_traffic_simulation` |

## 6. `historical_demand` (10,800 rows)
| Column | Type | Description |
| :--- | :--- | :--- |
| `timestamp` | string | Hourly timestamp over 90 days |
| `zone` | string | Bengaluru zone (`5` zones × `2,160` hours) |
| `hour`, `day_of_week`, `is_weekend` | int | Temporal features |
| `weather_condition`, `precipitation_mm` | mixed | Simulated weather condition |
| `incident_count` | int | Hourly simulated emergency call count |
| `data_source` | string | `synthetic_demand_history` |

## 7. `emergency_incidents` (450 rows)
| Column | Type | Description |
| :--- | :--- | :--- |
| `incident_id` | string | Unique incident ID (`INC_0001`..`INC_0450`) |
| `timestamp`, `zone`, `area`, `lat`, `lon`, `nearest_node_id` | mixed | Spatiotemporal incident location |
| `emergency_type` | string | `Cardiac`, `Trauma/RTA`, `Stroke`, `Respiratory`, `Obstetric`, `Burn`, `General Medical` |
| `priority` | int | `1` (Critical), `2` (High), `3` (Standard) |
| `severity_score` | float | Continuous acuity score `[0.05, 1.0]` |
| `weather_condition` | string | Weather at incident time |
| `status` | string | `active` (latest 12) or `resolved` |
| `data_source` | string | `synthetic_incident_log` |

## 8. `weather_conditions` (2,160 rows)
Hourly 90-day simulated Bengaluru weather (`timestamp`, `hour`, `day_of_week`, `weather_condition`, `temperature_c`, `precipitation_mm`, `visibility_km`, `data_source`).
