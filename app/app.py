import streamlit as st
import pandas as pd, joblib

st.title("🏠 RealEstate — Property Price Predictor")

model = joblib.load("../models/catboost_model.pkl")

st.sidebar.header("Enter Property Details")
sqft = st.number_input("Living Area (sqft)", 500, 10000)
beds = st.number_input("Bedrooms", 1, 10)
baths = st.number_input("Bathrooms", 1.0, 5.0)
schools = st.slider("Schools Nearby", 0, 10, 2)
airport = st.slider("Distance from Airport (km)", 0, 100, 20)

if st.button("Predict Price"):
    sample = pd.DataFrame([[sqft, beds, baths, schools, airport]],
                          columns=["living area", "number of bedrooms", "number of bathrooms",
                                   "Number of schools nearby", "Distance from the airport"])
    prediction = model.predict(sample)[0]
    st.success(f"Estimated Price: ₹{prediction:,.0f}")
