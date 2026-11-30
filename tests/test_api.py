"""API contract and validation tests."""
from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)

VALID_PAYLOAD = {
    "pm25_today": 120.0,
    "wind_kmph": 12.0,
    "humidity_pct": 55.0,
    "temp_c": 29.0,
    "traffic_index": 60.0,
    "stubble_fires": 10.0,
    "day_type": "weekday",
    "station_zone": "Central",
}


def test_health():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_prediction_contract():
    response = client.post("/predict", json=VALID_PAYLOAD)
    assert response.status_code == 200
    assert isinstance(response.json()["prediction"], float)


def test_rejects_high_stubble_fires():
    payload = {**VALID_PAYLOAD, "stubble_fires": 751}
    assert client.post("/predict", json=payload).status_code == 422


def test_rejects_low_pm25():
    payload = {**VALID_PAYLOAD, "pm25_today": 7.4}
    assert client.post("/predict", json=payload).status_code == 422


def test_rejects_unknown_zone():
    payload = {**VALID_PAYLOAD, "station_zone": "Unknown"}
    assert client.post("/predict", json=payload).status_code == 422
