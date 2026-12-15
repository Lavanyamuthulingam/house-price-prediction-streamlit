
import streamlit as st
import pandas as pd
import joblib

# Load trained model
@st.cache_resource
def load_model():
    return joblib.load("model.pkl")

model = load_model()

# Page configuration
st.set_page_config(
    page_title="House Price Prediction",
    page_icon="🏠",
    layout="centered"
)

st.title("🏠 House Price Prediction")
st.write("Enter house details to predict its estimated value.")

st.divider()

# User inputs
crim = st.slider("Crime Rate", 0.0, 90.0, 0.1)
zn = st.slider("Residential Land (%)", 0.0, 100.0, 10.0)
indus = st.slider("Industrial Area (%)", 0.0, 30.0, 5.0)
chas = st.selectbox("Charles River", [0, 1])
nox = st.slider("Nitric Oxide Level", 0.3, 0.9, 0.5)
rm = st.slider("Average Rooms", 3.0, 10.0, 6.0)
age = st.slider("Building Age (%)", 0.0, 100.0, 50.0)
dis = st.slider("Distance to Employment Centers", 1.0, 12.0, 4.0)
rad = st.slider("Highway Accessibility", 1, 24, 5)
tax = st.slider("Property Tax", 100, 800, 300)
ptratio = st.slider("Pupil Teacher Ratio", 10.0, 25.0, 18.0)
b = st.slider("Population Index", 0.0, 400.0, 350.0)
lstat = st.slider("Lower Status Population (%)", 1.0, 40.0, 12.0)

if st.button("Predict House Price"):

    input_data = pd.DataFrame([[
        crim, zn, indus, chas, nox, rm, age,
        dis, rad, tax, ptratio, b, lstat
    ]], columns=[
        "crim", "zn", "indus", "chas", "nox",
        "rm", "age", "dis", "rad", "tax",
        "ptratio", "b", "lstat"
    ])

    prediction = model.predict(input_data)[0]

    st.success("Prediction Completed!")

    st.metric(
        "Estimated House Value",
        f"${prediction * 1000:,.2f}"
    )

    st.info("This is an educational model estimate, not a real property valuation.")
