# AI-GENERATED: written by Claude (Anthropic) for the student, not by the student.
"""Local API and web page serving the versioned model.

Run:  uvicorn app.main:app --reload      then open http://127.0.0.1:8000
"""
import json
from datetime import datetime
from typing import Optional

import joblib
import pandas as pd
from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from src import config
from src.data import MONTHS, clean

STEM = f"incident_model_v{config.MODEL_VERSION}"
model = joblib.load(config.ARTIFACT_DIR / f"{STEM}.joblib")
metadata = json.loads((config.ARTIFACT_DIR / f"{STEM}.json").read_text())
PREDICTION_LOG = config.LOG_DIR / "predictions.jsonl"

app = FastAPI(title="TNR incident prediction", version=config.MODEL_VERSION)


class Visit(BaseModel):
    """One train calling at one station. Invalid input returns HTTP 422."""
    origin: str = "KGX"
    dest: str = "EDB"
    location: str = "YRK"
    dwell_time: Optional[float] = Field(3, ge=0, le=120)
    on_train_forecast: float = Field(150, ge=0, le=2000)
    off_train_forecast: float = Field(60, ge=0, le=2000)
    temp: float = Field(12, ge=-30, le=45)
    feels_like: float = Field(10, ge=-40, le=50)
    temp_min: float = Field(11, ge=-30, le=45)
    temp_max: float = Field(13, ge=-30, le=45)
    pressure: float = Field(1012, ge=900, le=1100)
    humidity: float = Field(80, ge=0, le=100)
    wind_speed: float = Field(4, ge=0, le=60)
    rain_1h: float = Field(0, ge=0, le=200)
    snow_1h: float = Field(0, ge=0, le=50)
    clouds_all: float = Field(75, ge=0, le=100)
    weather_main: str = "Clouds"
    month: str = Field("November", pattern="^(" + "|".join(MONTHS) + ")$")
    day: str = "Friday"
    location_hour: int = Field(17, ge=0, le=23)
    train_route_id: str = "E"
    train_service: int = Field(10, ge=0)


@app.get("/health")
def health():
    return {"status": "ok", **metadata}


@app.post("/predict")
def predict(visit: Visit):
    row = clean(pd.DataFrame([visit.model_dump()]).astype({"dwell_time": float}))
    probability = float(model.predict_proba(row)[0, 1])
    response = {"probability": round(probability, 4),
                "alert": probability >= metadata["threshold"],
                "threshold": metadata["threshold"],
                "model_version": metadata["version"]}
    # Every request is logged so that drift can be checked later.
    config.LOG_DIR.mkdir(exist_ok=True)
    with open(PREDICTION_LOG, "a") as handle:
        handle.write(json.dumps({"time": datetime.now().isoformat(timespec="seconds"),
                                 **visit.model_dump(), **response}) + "\n")
    return response


@app.get("/monitoring")
def monitoring():
    """Live summary of the requests served so far."""
    if not PREDICTION_LOG.exists():
        return {"requests": 0}
    log = pd.read_json(PREDICTION_LOG, lines=True)
    return {"requests": len(log),
            "mean_probability": round(float(log["probability"].mean()), 4),
            "alert_rate": round(float(log["alert"].mean()), 4)}


@app.get("/", response_class=HTMLResponse)
def home():
    fields = "".join(
        f'<label>{name}<input name="{name}" value="{field.default}"></label>'
        for name, field in Visit.model_fields.items())
    return f"""<!doctype html><meta charset="utf-8"><title>TNR incident risk</title>
<style>body{{font-family:sans-serif;max-width:640px;margin:24px auto}}
label{{display:flex;justify-content:space-between;margin:3px 0}}
#out{{font-size:1.4rem;margin-top:12px}}</style>
<h1>Incident risk at a station call</h1>
<form id="f">{fields}<button>Predict</button></form><div id="out"></div>
<script>
document.getElementById('f').onsubmit = async e => {{
  e.preventDefault();
  const body = Object.fromEntries(new FormData(e.target));
  const r = await fetch('/predict', {{method:'POST',
    headers:{{'Content-Type':'application/json'}}, body: JSON.stringify(body)}});
  const j = await r.json();
  document.getElementById('out').textContent = r.ok
    ? `Probability ${{(j.probability*100).toFixed(1)}}% - ${{j.alert ? 'ALERT: take action' : 'no action'}}`
    : 'Invalid input: ' + JSON.stringify(j.detail);
}};
</script>"""
