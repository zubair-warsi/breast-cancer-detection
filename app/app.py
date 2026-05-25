import streamlit as st
import numpy as np
import joblib
from sklearn.datasets import load_breast_cancer

# ============================
# LOAD MODEL AND SCALER
# ============================

import os

BASE_DIR = os.path.dirname(__file__)

model_path = os.path.join(BASE_DIR, "random_forest_model.pkl")

scaler_path = os.path.join(BASE_DIR, "scaler.pkl")

model = joblib.load(model_path)

scaler = joblib.load(scaler_path)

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
