# Deployment Guide

## 1. Local Execution (Windows / macOS / Linux)

### Prerequisites
- Python 3.11 or 3.12+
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

---

## 2. Streamlit Community Cloud Deployment (Free Public URL)

Because this prototype has **zero paid API dependencies**, uses **public role identification** (no login/secrets needed), and automatically generates datasets & trains models on cold boot, it deploys cleanly to **Streamlit Community Cloud**.

### Step-by-Step Instructions

1. **Create a new GitHub repository** (for example, `bengaluru-emergency-mobility-ai`) at [github.com/new](https://github.com/new) (leave it empty—no README or `.gitignore` needed).
2. **Push your local `master` branch to GitHub**:
   ```bash
   git remote add origin https://github.com/<your-username>/bengaluru-emergency-mobility-ai.git
   git push -u origin master
   ```
3. **Deploy on Streamlit Community Cloud**:
   - Visit [share.streamlit.io](https://share.streamlit.io/) and sign in with GitHub.
   - Click **Create app** → **Deploy a public app from GitHub**.
   - Select your repository, branch **`master`**, and main file path **`app.py`**.
   - Under **Advanced settings**, choose **Python 3.12**.
   - Leave **Secrets** blank (no API keys or credentials required).
   - Click **Deploy!**
4. **Cold-Boot Behavior (~20–40s on first visitor)**:
   - Since large generated `.parquet`/`.joblib` files are excluded via `.gitignore`, first startup runs `run_etl_pipeline()` and trains & caches `traffic_model_bundle.joblib` and `demand_model_bundle.joblib` once per container spin-up.
5. **Cloud Storage Caveat**:
   - Streamlit Community Cloud uses ephemeral container disk storage; active SQLite missions/logs (`database/emergency_mobility.db`) persist for the lifetime of the active container and reset on container sleep/redeploy. For persistent cloud storage, set `DATABASE_URL` in Streamlit Secrets to an external PostgreSQL URI.

---

## 3. Docker Execution

```bash
# Build image
docker build -t bengaluru-ems-mobility:latest .

# Run container locally
docker run --rm -p 8501:8501 --env-file .env.example bengaluru-ems-mobility:latest
```

> **Note:** Docker was not installed in the local build environment, so `Dockerfile` is authored for container builds (`python:3.12-slim`, non-root user, healthcheck) and has not been built or executed via `docker run` on this machine.

---

## 4. Optional Local Ollama Assistant

To enable local LLM explanations (disabled by default; local/self-hosted only):
1. Install Ollama locally and pull an open-source model (`ollama pull llama3.2`).
2. Set `OLLAMA_ENABLED=true` and `OLLAMA_MODEL=llama3.2` in `.env`.
3. Restart Streamlit. If Ollama is unreachable, the app falls back to deterministic explanations automatically.
