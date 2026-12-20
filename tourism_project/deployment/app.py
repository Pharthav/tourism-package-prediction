"""Streamlit app to predict if a customer will buy the Wellness Tourism Package.

Uses best_model.joblib, which the GitHub Actions pipeline trains and commits to this folder.
"""
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

MODEL_PATH = Path(__file__).parent / "best_model.joblib"


@st.cache_resource  # cache so the model loads only once
def load_model():
    return joblib.load(MODEL_PATH)


st.title("Wellness Tourism Package: Purchase Prediction")
st.write("Enter a customer's details to predict whether they will buy the Wellness Tourism Package.")

if not MODEL_PATH.exists():
    st.error("best_model.joblib not found. Run the GitHub Actions pipeline first. It commits the trained model to this folder.")
    st.stop()
model = load_model()

yes_no = {"Yes": 1, "No": 0}

# dropdown options use the cleaned categories from prep.py
st.subheader("Customer details")
col1, col2 = st.columns(2)
with col1:
    age = st.number_input("Age", min_value=18, max_value=61, value=35)
    gender = st.selectbox("Gender", ["Male", "Female"])
    marital_status = st.selectbox("Marital status", ["Married", "Single", "Divorced"])
    occupation = st.selectbox("Occupation", ["Salaried", "Small Business", "Large Business", "Free Lancer"])
    monthly_income = st.number_input("Monthly income", min_value=1000, max_value=98678, value=23000, step=500)
    city_tier = st.selectbox("City tier (1 = most developed)", [1, 2, 3])
    passport = st.selectbox("Has a passport?", list(yes_no))
    own_car = st.selectbox("Owns a car?", list(yes_no))
with col2:
    num_persons = st.number_input("People visiting (incl. customer)", min_value=1, max_value=5, value=3)
    num_children = st.number_input("Children under 5 visiting", min_value=0, max_value=3, value=1)
    num_trips = st.number_input("Trips per year (average)", min_value=1, max_value=22, value=3)
    property_star = st.selectbox("Preferred hotel rating (stars)", [3, 4, 5])

st.subheader("Sales interaction")
col3, col4 = st.columns(2)
with col3:
    type_of_contact = st.selectbox("Type of contact", ["Self Enquiry", "Company Invited"])
    product_pitched = st.selectbox("Product pitched", ["Basic", "Deluxe", "Standard", "Super Deluxe", "King"])
    pitch_satisfaction = st.slider("Pitch satisfaction score", min_value=1, max_value=5, value=3)
with col4:
    duration_of_pitch = st.number_input("Duration of pitch (minutes)", min_value=5, max_value=127, value=15)
    num_followups = st.number_input("Number of follow-ups", min_value=1, max_value=6, value=4)

# one-row DataFrame with the same columns used in training
row = {
    "Age": age,
    "TypeofContact": type_of_contact,
    "CityTier": city_tier,
    "DurationOfPitch": duration_of_pitch,
    "Occupation": occupation,
    "Gender": gender,
    "NumberOfPersonVisiting": num_persons,
    "NumberOfFollowups": num_followups,
    "ProductPitched": product_pitched,
    "PreferredPropertyStar": property_star,
    "MaritalStatus": marital_status,
    "NumberOfTrips": num_trips,
    "Passport": yes_no[passport],
    "PitchSatisfactionScore": pitch_satisfaction,
    "OwnCar": yes_no[own_car],
    "NumberOfChildrenVisiting": num_children,
    "MonthlyIncome": monthly_income,
}
# use the model's own column order
input_df = pd.DataFrame([row])[list(model.feature_names_in_)]

st.subheader("Input sent to the model")
st.dataframe(input_df, hide_index=True)

if st.button("Predict"):
    proba = float(model.predict_proba(input_df)[0, 1])
    label = int(model.predict(input_df)[0])
    if label == 1:
        st.success(f"Likely to BUY the package (probability {proba:.1%}).")
    else:
        st.info(f"Unlikely to buy the package (probability of buying {proba:.1%}).")
