# SIH 2026 — AI-Based Detection and Classification of Industrial Fires and Persistent Thermal Sources

## What this prototype does
- Pulls NASA FIRMS VIIRS active-fire detections for a bounding box.
- Works in DEMO mode if `FIRMS_MAP_KEY` is not configured, so the UI can be tested offline from NASA.
- Clusters nearby detections spatially.
- Measures temporal persistence across observation dates.
- Queries OpenStreetMap/Overpass for industrial land use, roads, railways, hospitals and schools around each cluster.
- Produces an explainable risk score and AI classification.
- Shows results on an interactive Leaflet map.

## 1. Install
Python 3.11 is recommended.

```bash
python -m venv .venv
# Windows
.venv\\Scripts\\activate
# Linux/macOS
source .venv/bin/activate
pip install -r requirements.txt
```

## 2. NASA FIRMS key
Request a free MAP_KEY from the official NASA FIRMS API page. Put it in `.env` or export it:

```text
FIRMS_MAP_KEY=YOUR_KEY
FIRMS_SOURCE=VIIRS_NOAA21_NRT
```

If no key is supplied, the project automatically runs with deterministic DEMO data.

## 3. Run
```bash
uvicorn backend.main:app --reload
```
Open `http://127.0.0.1:8000`.

## 4. Docker
```bash
cp .env.example .env
# edit .env and add FIRMS_MAP_KEY
# then
 docker compose up --build
```

## API
- `GET /api/health`
- `GET /api/fires?lat=11.0168&lon=76.9558&radius_km=60&days=7`
- `GET /api/osm?lat=11.0168&lon=76.9558&radius_m=1500`

## AI note
The included Random Forest is a runnable baseline trained from synthetic domain-inspired samples. For the final SIH submission, replace `model()` with a model trained on a curated labelled dataset of FIRMS detections + OSM context + verified incident labels. This avoids claiming that synthetic labels are ground truth.

## Production improvements
1. Store raw FIRMS observations in PostGIS.
2. Add Sentinel-2/Landsat thermal/context imagery where licensing and latency permit.
3. Train a calibrated classifier on verified industrial fire, vegetation fire and persistent thermal-source labels.
4. Add temporal sequence features, weather/wind, land-cover and industrial facility type.
5. Add authentication, rate limiting, alert queues and audit logs.
6. Add SMS/email/WhatsApp integrations only after consent and operational approval.
