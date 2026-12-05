"""
app/main.py
FastAPI prediction service for the malaria risk model.

Run (from the project folder):  uvicorn app.main:app --reload
Docs:                            http://127.0.0.1:8000/docs
"""

import json
import logging
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(name)s | %(message)s")
logger = logging.getLogger("malaria_api")

ARTIFACT_DIR = Path(__file__).resolve().parent.parent / "artifacts"
MODEL_PATH = ARTIFACT_DIR / "model.joblib"
METADATA_PATH = ARTIFACT_DIR / "metadata.json"

# Filled once at startup, reused by every request
state = {"model": None, "metadata": {}}


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load the trusted model and metadata ONCE when the service starts."""
    try:
        state["model"] = joblib.load(MODEL_PATH)
        with open(METADATA_PATH, encoding="utf-8") as f:
            state["metadata"] = json.load(f)
        logger.info("Model loaded: %s", state["metadata"].get("model_version"))
    except FileNotFoundError:
        logger.error("Model artifact not found in %s. Run: python train_model.py", ARTIFACT_DIR)
    yield
    logger.info("Service stopped")


app = FastAPI(title="Malaria Risk Prediction API",
              description="Predicts Low / Medium / High malaria risk for a district in Rwanda (synthetic demo).",
              version="1.0.0", lifespan=lifespan)


# ---------- Request schema (input rules) ----------
class PredictionInput(BaseModel):
    # extra="forbid": reject unexpected fields (e.g. a person's name)
    model_config = ConfigDict(extra="forbid", json_schema_extra={"examples": [{
        "area_name": "Bugesera", "monthly_rainfall_mm": 150, "average_temperature_c": 25,
        "relative_humidity_pct": 85, "stagnant_water_present": 1, "mosquito_density_index": 8,
        "insecticide_treated_net_usage_pct": 40, "indoor_residual_spraying_coverage_pct": 20,
        "population_density_per_km2": 700, "distance_to_standing_water_km": 0.3,
        "reported_malaria_cases_previous_30_days": 15}]})

    area_name: Literal["Bugesera", "Gasabo", "Gatsibo", "Kayonza", "Kicukiro",
                       "Ngoma", "Nyagatare", "Nyarugenge", "Ruhango", "Rwamagana"]
    monthly_rainfall_mm: float = Field(ge=0, le=1000)
    average_temperature_c: float = Field(ge=5, le=40)
    relative_humidity_pct: float = Field(ge=0, le=100)
    stagnant_water_present: Literal[0, 1]
    mosquito_density_index: float = Field(ge=0, le=50)
    insecticide_treated_net_usage_pct: float = Field(ge=0, le=100)
    indoor_residual_spraying_coverage_pct: float = Field(ge=0, le=100)
    population_density_per_km2: float = Field(gt=0, le=20000)
    distance_to_standing_water_km: float = Field(ge=0, le=100)
    reported_malaria_cases_previous_30_days: int = Field(ge=0, le=10000)


class PredictionOutput(BaseModel):
    risk_level: Literal["Low", "Medium", "High"]
    advice: str
    model_version: str
    disclaimer: str


ADVICE = {
    "High": "Prioritise this area for bed nets, spraying and surveillance.",
    "Medium": "Keep monitoring and prepare prevention resources.",
    "Low": "Continue routine prevention and monitoring.",
}


# ---------- Endpoints ----------
@app.get("/health")
def health():
    """Is the service running AND is the model loaded?"""
    return {"status": "ok", "model_loaded": state["model"] is not None}


@app.get("/version")
def version():
    """Which model is running, and how it performed."""
    md = state["metadata"]
    return {"model_version": md.get("model_version", "not loaded"),
            "trained_at_utc": md.get("trained_at_utc"),
            "validation_macro_f1_cv5": md.get("validation_macro_f1_cv5"),
            "test_macro_f1": md.get("test_macro_f1"),
            "runtime_version": md.get("runtime_version")}


@app.get("/model-info")
def model_info():
    """The inputs the model needs and the answers it can give."""
    md = state["metadata"]
    return {"feature_schema": md.get("feature_schema"), "districts": md.get("districts"),
            "classes": md.get("classes"), "disclaimer": md.get("disclaimer")}


@app.post("/predict", response_model=PredictionOutput)
def predict(payload: PredictionInput):
    """Validated input -> saved pipeline -> risk level."""
    if state["model"] is None:
        logger.error("Prediction requested but model is not loaded")
        raise HTTPException(status_code=503, detail="Model not loaded. Run python train_model.py and restart the API.")

    row = pd.DataFrame([payload.model_dump()])[state["metadata"]["feature_schema"]]  # same column order as training
    risk = str(state["model"].predict(row)[0])   # str() avoids NumPy types in the JSON
    md = state["metadata"]
    logger.info("/predict | 200 | %s | risk=%s", md["model_version"], risk)   # no full input logged
    return PredictionOutput(risk_level=risk, advice=ADVICE[risk],
                            model_version=md["model_version"], disclaimer=md["disclaimer"])
