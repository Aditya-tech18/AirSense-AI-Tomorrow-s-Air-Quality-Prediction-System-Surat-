"""FastAPI serving application for AirSense AI."""
import os
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, ConfigDict, Field
from typing import Literal

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = Path(os.getenv("AIRSENSE_MODEL_PATH", ROOT / "models/model.joblib"))
FEATURES = [
    "pm25_today", "wind_kmph", "humidity_pct", "temp_c",
    "traffic_index", "stubble_fires", "day_type", "station_zone",
]

model = joblib.load(MODEL_PATH)

app = FastAPI(
    title="AirSense AI API",
    description="Next-day PM2.5 prediction service for Surat.",
    version="1.0.0",
)


class PredictionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    pm25_today: float = Field(ge=7.5)
    wind_kmph: float = Field(ge=0)
    humidity_pct: float = Field(ge=0, le=100)
    temp_c: float
    traffic_index: float = Field(ge=0)
    stubble_fires: float = Field(ge=0, le=750)
    day_type: Literal["weekday", "weekend", "festival"]
    station_zone: Literal["Central", "Residential", "Industrial"]


class PredictionResponse(BaseModel):
    prediction: float


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict", response_model=PredictionResponse)
def predict(request: PredictionRequest):
    features = pd.DataFrame(
        [request.model_dump()],
        columns=FEATURES,
    )
    prediction = float(model.predict(features)[0])
    return {"prediction": prediction}


from app.dashboard_data import router as dashboard_router
app.include_router(dashboard_router)


from fastapi.responses import FileResponse

DASHBOARD_DIR = ROOT / "dashboard" / "stitch"

@app.get("/", include_in_schema=False)
def dashboard_home_page():
    return FileResponse(DASHBOARD_DIR / "home.html")

@app.get("/city-insights", include_in_schema=False)
def dashboard_city_page():
    return FileResponse(DASHBOARD_DIR / "city-insights.html")

@app.get("/action-guide", include_in_schema=False)
def dashboard_action_page():
    return FileResponse(DASHBOARD_DIR / "action-guide.html")


@app.get("/dashboard.js", include_in_schema=False)
def dashboard_javascript():
    return FileResponse(DASHBOARD_DIR / "dashboard.js", media_type="application/javascript")

