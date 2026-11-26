# Security Documentation

## Implemented Security Controls

1. **Input & Coordinate Validation (`src/utils/validators.py`)**
   - Every user coordinate input is checked for numeric finiteness (`math.isfinite`) and constrained to Bengaluru's bounding box (`12.80 <= lat <= 13.16`, `77.44 <= lon <= 77.79`).
   - Categorical inputs (`emergency_type`, `weather_condition`, `road_type`, `priority`) are strictly checked against allow-lists (`VALID_EMERGENCY_TYPES`, `VALID_WEATHER_CONDITIONS`, `VALID_PRIORITIES`).
   - File upload validation (`validate_upload_file`) enforces allow-listed extensions (`.csv`, `.json`), blocks path separators (`/` and `\`) and `..`, and caps file size at `5 MB`.
   - `validate_safe_subpath` enforces path containment to block directory traversal.

2. **SQL Injection Prevention (`database/schema.py`)**
   - All database reads and writes use SQLAlchemy ORM or parameterized `text(...)` queries (`:zone`, `:limit`).
   - Dynamic table names are validated against `Base.metadata.tables.keys()` before executing any statement.
   - No raw database administration panel is exposed in the Streamlit UI.

3. **Secret & Configuration Hygiene (`.env.example`, `.gitignore`, `configs/settings.py`)**
   - Configuration uses environment variables (`DATABASE_URL`, `OLLAMA_BASE_URL`, etc.) with safe local defaults.
   - `.env`, `*.db`, `*.key`, `*.pem`, and `secrets/` are excluded from Git via `.gitignore`.
   - No paid API keys, cloud credentials, or hardcoded passwords exist anywhere in the codebase (verified by automated regex scan in `tests/test_security_and_integration.py`).

4. **Safe Execution & Minimal PII**
   - No `eval()`, `exec()`, or `shell=True` subprocess execution is used.
   - Synthetic datasets contain zero personally identifiable patient names, phone numbers, or national IDs.
   - Optional local Ollama integration (`src/evaluation/ollama_explainer.py`) is off by default (`OLLAMA_ENABLED=false`), bounded by `OLLAMA_TIMEOUT_SECONDS`, and strictly read-only with respect to optimization outputs.

5. **Public Role Identification Disclaimer (`app.py`)**
   - The landing page provides public role selection (**Continue as Dispatcher** / **Continue as Driver**) backed solely by Streamlit `session_state` with zero authentication, accounts, passwords, or personal data collection.
   - **Important:** Role identification is strictly for demonstration workflow separation and is **not** secure access control. Do not expose real patient PII or privileged administrative endpoints on a public deployment without proper external identity controls.

6. **Container Hardening (`Dockerfile`)**
   - Runs as a dedicated non-root user (`appuser`) inside `python:3.12-slim` with a built-in `/_stcore/health` check.
