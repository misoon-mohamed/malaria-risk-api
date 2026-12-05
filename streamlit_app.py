"""
streamlit_app.py
User interface for the malaria risk API.
The API (not Streamlit) owns the trained model: this page only collects inputs,
sends them to POST /predict and shows the answer.

Run (while the API is running in another terminal):  streamlit run streamlit_app.py
"""

import os

import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://127.0.0.1:8000")
DISTRICTS = ["Bugesera", "Gasabo", "Gatsibo", "Kayonza", "Kicukiro",
             "Ngoma", "Nyagatare", "Nyarugenge", "Ruhango", "Rwamagana"]
COLORS = {"Low": "#00936f", "Medium": "#b57c00", "High": "#d23b3c"}

st.set_page_config(page_title="Malaria Risk Prediction · Rwanda", page_icon="🦟", layout="wide")
st.title("🦟 Malaria Risk Prediction · Rwanda")
st.caption("Enter an area's data to get its malaria risk level (Low, Medium or High). "
           "Synthetic learning demo: for planning support only.")

# ---------- Service status ----------
try:
    health = requests.get(f"{API_URL}/health", timeout=5).json()
    version = requests.get(f"{API_URL}/version", timeout=5).json()
    if health.get("model_loaded"):
        st.success(f"API online · model version **{version.get('model_version')}**")
    else:
        st.warning("API online, but the model is not loaded. Run `python train_model.py` and restart the API.")
except requests.exceptions.RequestException:
    st.error(f"Cannot contact the API at {API_URL}. Start it with: `uvicorn app.main:app --reload`")

# ---------- Input form ----------
with st.form("prediction_form"):
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Area and weather")
        area_name = st.selectbox("District", DISTRICTS)
        population = st.number_input("Population density (people per km²)", 1.0, 20000.0, 500.0, step=10.0)
        rainfall = st.number_input("Monthly rainfall (mm)", 0.0, 1000.0, 90.0, step=5.0)
        temperature = st.number_input("Average temperature (°C)", 5.0, 40.0, 24.0, step=0.5)
        humidity = st.slider("Relative humidity (%)", 0.0, 100.0, 70.0)
    with col2:
        st.subheader("Mosquitoes, prevention and cases")
        mosquito = st.number_input("Mosquito density index", 0.0, 50.0, 4.0, step=0.1,
                                   help="Training data range: 0 to about 12.5")
        stagnant = st.radio("Stagnant water present?", ["No", "Yes"], horizontal=True)
        distance = st.number_input("Distance to standing water (km)", 0.0, 100.0, 1.2, step=0.1)
        nets = st.slider("Bed net use (%)", 0.0, 100.0, 60.0)
        spraying = st.slider("Indoor spraying coverage (%)", 0.0, 100.0, 45.0)
        cases = st.number_input("Malaria cases, previous 30 days", 0, 10000, 7, step=1)
    submitted = st.form_submit_button("Predict risk", type="primary")

# ---------- Call the API and show the result ----------
if submitted:
    payload = {
        "area_name": area_name,
        "monthly_rainfall_mm": rainfall,
        "average_temperature_c": temperature,
        "relative_humidity_pct": humidity,
        "stagnant_water_present": 1 if stagnant == "Yes" else 0,
        "mosquito_density_index": mosquito,
        "insecticide_treated_net_usage_pct": nets,
        "indoor_residual_spraying_coverage_pct": spraying,
        "population_density_per_km2": population,
        "distance_to_standing_water_km": distance,
        "reported_malaria_cases_previous_30_days": int(cases),
    }
    try:
        r = requests.post(f"{API_URL}/predict", json=payload, timeout=8)
        if r.status_code == 200:
            result = r.json()
            level = result["risk_level"]
            st.markdown(
                f"<div style='background:{COLORS[level]};color:white;padding:22px;border-radius:12px;"
                f"text-align:center'><div style='font-size:42px;font-weight:700'>{level}</div>"
                f"<div>predicted malaria risk</div></div>", unsafe_allow_html=True)
            st.write(f"**Advice:** {result['advice']}")
            st.caption(f"Model version: {result['model_version']} · {result['disclaimer']}")
        elif r.status_code == 422:
            st.error("Please check your input:")
            for err in r.json().get("detail", []):
                st.write(f"• **{err['loc'][-1]}**: {err['msg']}")
        else:
            st.error(f"The API returned an error ({r.status_code}). Please try again.")
    except requests.exceptions.RequestException:
        st.error("Cannot contact the API. Is it running? Start it with: `uvicorn app.main:app --reload`")
