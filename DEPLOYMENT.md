# Deployment Guide

## 1. Local Execution (Windows / macOS / Linux)

### Prerequisites
- Python 3.12+
- `pip`

### Setup & Run
```bash
# 1. Create and activate a virtual environment (recommended)
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Copy environment template (optional customization)
cp .env.example .env

# 4. Run ETL & verify tests
python -c "from src.data_processing.etl_pipeline import run_etl_pipeline; run_etl_pipeline()"
pytest tests/ -v

# 5. Launch Streamlit dashboard
streamlit run app.py
```

The app starts at `http://localhost:8501` and automatically builds datasets or trains model artifacts on first boot if `data/processed/` or `models/` are empty.

## 2. Docker Execution

```bash
# Build image
docker build -t bengaluru-ems-mobility:latest .

# Run container locally
docker run --rm -p 8501:8501 --env-file .env.example bengaluru-ems-mobility:latest
```

> **Note:** Docker was not installed in the build verification environment, so the `Dockerfile` has been authored and structured for container builds (`python:3.12-slim`, non-root user, healthcheck) but has not been built or executed via `docker run` on this machine.

## 3. Optional Local Ollama Assistant

To enable local LLM explanations (disabled by default):
1. Install Ollama locally and pull an open-source model (`ollama pull llama3.2`).
2. Set `OLLAMA_ENABLED=true` and `OLLAMA_MODEL=llama3.2` in `.env`.
3. Restart Streamlit. If Ollama is unreachable, the app falls back to deterministic explanations automatically.
