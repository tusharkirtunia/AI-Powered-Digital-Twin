# Digital Twin Health

AI-powered Digital Twin health platform scaffold with a FastAPI backend, React frontend, ML workspace, infrastructure templates, and a synthetic wearable data generator.

## Project Structure

- `backend/`: FastAPI app, SQLAlchemy models, routers, schemas, middleware, and ML service hooks.
- `frontend/`: React application scaffold with placeholder pages and components.
- `ml/`: Notebook workspace and saved model directory.
- `data/`: Raw, processed, and synthetic datasets.
- `scripts/`: Utilities for data generation, ETL, seeding, and model training.
- `infra/`: Docker and environment configuration.
- `tests/`: Basic backend and ML test placeholders.

## Quick Start

### 1. Create a virtual environment

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Generate synthetic wearable data

```bash
python scripts/generate_wearable_data.py
```

Custom example:

```bash
python scripts/generate_wearable_data.py --users 500 --days 30 --output data/raw/wearable_30d.csv
```

### 3. Run the backend

```bash
cd backend
uvicorn app.main:app --reload
```

Backend healthcheck:

```bash
curl http://127.0.0.1:8000/health
```

### 4. Run the frontend

```bash
cd frontend
npm install
npm start
```

## Docker

From the `infra/` directory:

```bash
docker compose up --build
```

This scaffold includes:

- TimescaleDB-ready database settings
- API router placeholders for auth, vitals, predictions, scenarios, and explainability
- ML stubs for training, inference, SHAP explainability, and simulation
- Synthetic wearable data generation with circadian patterns, dropout, and sensor glitches

## Synthetic Data Details

The generator outputs one row per 5-minute interval with these fields:

- `user_id`, `timestamp`
- `heart_rate`, `hrv_ms`, `steps_per_min`, `calories_burned`
- `spo2_percent`, `skin_temp_celsius`
- `activity_type`, `sleep_stage`
- `systolic_bp`, `diastolic_bp`, `stress_score`
- `age`, `bmi`, `gender`

Behavior included:

- Circadian heart-rate variation with daytime peaks and overnight lows
- Sleep-only stages between 22:00 and 07:00
- Sleep apnea dips for 5% of users
- Missing values to mimic wearable dropout
- Sensor glitch outliers

## Next Steps

- Replace placeholder routers and models with production logic.
- Add Alembic migrations and TimescaleDB hypertable creation.
- Implement authentication, ingestion pipelines, and model persistence.
- Expand frontend screens and connect them to the backend API.
