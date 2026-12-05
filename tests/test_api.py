"""
tests/test_api.py
Automated API tests. Run from the project folder:  python -m pytest -q
(Run python train_model.py first so the model artifact exists.)
"""

from fastapi.testclient import TestClient

from app.main import app

VALID = {
    "area_name": "Bugesera",
    "monthly_rainfall_mm": 150,
    "average_temperature_c": 25,
    "relative_humidity_pct": 85,
    "stagnant_water_present": 1,
    "mosquito_density_index": 8,
    "insecticide_treated_net_usage_pct": 40,
    "indoor_residual_spraying_coverage_pct": 20,
    "population_density_per_km2": 700,
    "distance_to_standing_water_km": 0.3,
    "reported_malaria_cases_previous_30_days": 15,
}


def test_health_reports_model_loaded():
    with TestClient(app) as client:
        r = client.get("/health")
        assert r.status_code == 200
        assert r.json()["model_loaded"] is True


def test_valid_prediction_returns_200():
    with TestClient(app) as client:
        r = client.post("/predict", json=VALID)
        assert r.status_code == 200
        body = r.json()
        assert body["risk_level"] in {"Low", "Medium", "High"}
        assert body["model_version"] == "malaria-svm-v1"


def test_humidity_out_of_range_returns_422():
    with TestClient(app) as client:
        r = client.post("/predict", json={**VALID, "relative_humidity_pct": 130})
        assert r.status_code == 422


def test_missing_field_returns_422():
    bad = {k: v for k, v in VALID.items() if k != "monthly_rainfall_mm"}
    with TestClient(app) as client:
        r = client.post("/predict", json=bad)
        assert r.status_code == 422


def test_unknown_district_returns_422():
    with TestClient(app) as client:
        r = client.post("/predict", json={**VALID, "area_name": "Musanze"})
        assert r.status_code == 422


def test_extra_personal_field_returns_422():
    with TestClient(app) as client:
        r = client.post("/predict", json={**VALID, "full_name": "John Doe"})
        assert r.status_code == 422
