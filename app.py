import sys
from pathlib import Path
import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

MODEL_PATH = ROOT / "models" / "flight_price_model.joblib"

st.set_page_config(page_title="Flight Price Estimator", page_icon="✈️", layout="centered")
st.title("✈️ Flight Price Prediction")
st.write("Estimate a flight fare from journey details. Predictions are estimates based on historical training data.")

if not MODEL_PATH.exists():
    st.error("Trained model not found. Run all cells in notebooks/Flight_Price_Prediction_End_to_End.ipynb and save the model first.")
    st.stop()

model = joblib.load(MODEL_PATH)

airlines = ["IndiGo", "Air India", "Jet Airways", "SpiceJet", "Multiple carriers", "GoAir", "Vistara", "Air Asia", "Other"]
cities = ["Banglore", "Delhi", "Cochin", "Kolkata", "Hyderabad", "Chennai", "Mumbai"]
stops = ["non-stop", "1 stop", "2 stops", "3 stops", "4 stops"]

with st.form("flight_inputs"):
    airline = st.selectbox("Airline", airlines)
    source = st.selectbox("Source", cities)
    destination = st.selectbox("Destination", cities, index=1)
    journey_date = st.date_input("Date of journey")
    dep_time = st.time_input("Departure time")
    arrival_time = st.time_input("Arrival time")
    duration_h = st.number_input("Duration (hours)", min_value=0, max_value=60, value=2)
    duration_m = st.number_input("Additional minutes", min_value=0, max_value=59, value=30)
    total_stops = st.selectbox("Total stops", stops)
    additional_info = st.selectbox("Additional information", ["No info", "In-flight meal not included", "No check-in baggage included", "1 Short layover", "Other"])
    route = st.text_input("Route (optional)", value="")
    submitted = st.form_submit_button("Predict flight price")

if submitted:
    row = pd.DataFrame([{
        "Airline": airline,
        "Date_of_Journey": journey_date.strftime("%d/%m/%Y"),
        "Source": source,
        "Destination": destination,
        "Route": route if route.strip() else "Unknown",
        "Dep_Time": dep_time.strftime("%H:%M"),
        "Arrival_Time": arrival_time.strftime("%H:%M"),
        "Duration": f"{duration_h}h {duration_m}m",
        "Total_Stops": total_stops,
        "Additional_Info": additional_info
    }])
    prediction = float(model.predict(row)[0])
    st.success(f"Estimated fare: ₹{prediction:,.0f}")
    st.caption("This is a model estimate, not a live airline quote. Actual fares vary with booking time, availability, demand, taxes and airline pricing.")
