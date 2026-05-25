import streamlit as st
import numpy as np
import joblib
from sklearn.datasets import load_breast_cancer

# ============================
# LOAD MODEL AND SCALER
# ============================

model = joblib.load("random_forest_model.pkl")

scaler = joblib.load("scaler.pkl")

data = load_breast_cancer()

# ============================
# PAGE TITLE
# ============================

st.title("Breast Cancer Detection System")

st.write("Enter the feature values below:")

# ============================
# INPUT FIELDS
# ============================

features = []

for feature in data.feature_names:

    value = st.number_input(feature, value=0.0)

    features.append(value)

# ============================
# PREDICTION BUTTON
# ============================

if st.button("Predict"):

    input_data = np.array(features).reshape(1, -1)

    input_data = scaler.transform(input_data)

    prediction = model.predict(input_data)

    probability = model.predict_proba(input_data)

    confidence = np.max(probability)

    if prediction[0] == 1:

        st.success("Prediction: Benign")

    else:

        st.error("Prediction: Malignant")

    st.write(f"Confidence Score: {confidence:.2f}")