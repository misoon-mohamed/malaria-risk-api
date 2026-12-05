# AI-Based Malaria Risk Level Prediction for Rwanda

A FastAPI prediction service with a Streamlit interface. A public health officer enters
an area's data (district, weather, mosquito habitat, prevention and recent cases), and the
service returns the malaria risk level: **Low**, **Medium** or **High**.

> **Important:** the dataset is **synthetic classroom data** (600 records, 10 districts).
> This is a learning demo, not a validated public-health warning system.

## Project structure

```
malaria-risk-api/
├── data/synthetic_malaria_risk_training_data.csv   training data (synthetic)
├── train_model.py            trains and saves the complete pipeline
├── artifacts/
│   ├── model.joblib          preprocessing + SVM (created by train_model.py)
│   └── metadata.json         model version, input schema, metrics, runtime versions
├── app/main.py               FastAPI: /health, /version, /model-info, /predict
├── streamlit_app.py          user interface (calls the API)
├── tests/test_api.py         6 automated API tests
├── requirements.txt
├── Dockerfile                optional container build
└── README.md
```

## Requirements

- **Python 3.12** (tested). Windows, macOS or Linux.

## How to run (Windows)

Open a terminal **in the project folder**, then:

```powershell
# 1. Create and activate a virtual environment
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
#   (Command Prompt instead of PowerShell:  .venv\Scripts\activate.bat)

# 2. Install the packages
python -m pip install -r requirements.txt

# 3. Train the model and create the artifacts
python train_model.py

# 4. Start the API (keep this terminal open)
uvicorn app.main:app --reload
```

Check it works:
- http://127.0.0.1:8000/health  →  `{"status": "ok", "model_loaded": true}`
- http://127.0.0.1:8000/version →  model version and metrics
- http://127.0.0.1:8000/docs    →  interactive API page (try POST /predict)

**5. Start the user interface** in a **second** terminal (same folder):

```powershell
.venv\Scripts\Activate.ps1
streamlit run streamlit_app.py
```

The interface opens at http://localhost:8501.

macOS/Linux: use `python3 -m venv .venv` and `source .venv/bin/activate`.

## Example request and response

`POST /predict`
```json
{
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
  "reported_malaria_cases_previous_30_days": 15
}
```

Response (HTTP 200):
```json
{
  "risk_level": "High",
  "advice": "Prioritise this area for bed nets, spraying and surveillance.",
  "model_version": "malaria-svm-v1",
  "disclaimer": "Synthetic learning demo only. Not validated for real public-health decisions."
}
```

## Input rules (validation)

| Field | Allowed values |
|---|---|
| area_name | one of the 10 training districts |
| relative_humidity_pct, insecticide_treated_net_usage_pct, indoor_residual_spraying_coverage_pct | 0 – 100 |
| average_temperature_c | 5 – 40 |
| stagnant_water_present | 0 or 1 |
| rainfall, mosquitoes, distance, cases | 0 or more |
| population_density_per_km2 | more than 0 |
| extra fields (e.g. a person's name) | rejected |

Invalid or missing values return **HTTP 422** with the name of the wrong field.

## Run the tests

```powershell
python -m pytest -q
```

Expected: `6 passed`. Tests cover: health check, a valid prediction (200), humidity 130 (422),
a missing field (422), an unknown district (422) and an extra personal field (422).

## Model

| Item | Value |
|---|---|
| Model | SVM (default settings) inside a Pipeline with median imputation, scaling and one-hot encoding |
| Split | stratified 80/20, random_state 42 (480 train / 120 test) |
| Validation macro F1 (5-fold CV) | 0.763 |
| Test accuracy / macro F1 | 0.867 / 0.837 |
| Test High-risk recall | 0.90, with no High-risk area predicted as Low |
| Version | malaria-svm-v1 (see artifacts/metadata.json) |

## Deployment choice

We deployed **locally** (http://127.0.0.1:8000), as recommended for this course. The data is
synthetic and the service has no authentication, so it should not be exposed publicly
without a security plan. A Dockerfile is included as an optional, repeatable way to run the API:

```powershell
python train_model.py
docker build -t malaria-risk-api:1.0 .
docker run --rm -p 8000:8000 malaria-risk-api:1.0
```

## Restarting the service

1. Open a terminal in the project folder and activate `.venv`.
2. Run `uvicorn app.main:app --reload`.
3. In a second terminal: activate `.venv`, then `streamlit run streamlit_app.py`.

## Troubleshooting

| Problem | Fix |
|---|---|
| `pip install` fails with "metadata-generation-failed" while building scikit-learn | Python version too new for the package. **Fix we used:** install Python 3.12 and create the environment with `py -3.12 -m venv .venv`. |
| `ModuleNotFoundError` | The virtual environment is not active. Run `.venv\Scripts\Activate.ps1`. |
| `/health` shows `model_loaded: false` | Run `python train_model.py`, then restart the API. |
| Streamlit says "Cannot contact the API" | Start the API first in another terminal. |
| "Address already in use" | Another program uses port 8000. Close it, or run `uvicorn app.main:app --port 8001` and set `API_URL=http://127.0.0.1:8001` before starting Streamlit. |
| PowerShell blocks `Activate.ps1` | Run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once, or use Command Prompt with `activate.bat`. |

## Limitations

- Synthetic data: values were generated by a computer, so real-world performance is unknown.
- Small test set (120 rows): scores can vary by about ±0.03.
- Medium is the hardest class (test F1 0.70).
- No authentication, HTTPS or rate limiting: for local use only.
