
import streamlit as st
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
import os

# Load and train model
df = pd.read_csv(os.path.expanduser("~/Desktop/heart_failure_clinical_records_dataset.csv"))
X = df.drop(["DEATH_EVENT", "time"], axis=1)
y = df["DEATH_EVENT"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# App
st.title("❤️ Heart Failure Risk Predictor")
st.write("Enter patient details below to predict mortality risk.")

col1, col2 = st.columns(2)

with col1:
    age = st.number_input("Age", min_value=1, max_value=120, value=60)
    ejection_fraction = st.number_input("Ejection Fraction (%)", min_value=1, max_value=100, value=38)
    serum_creatinine = st.number_input("Serum Creatinine", min_value=0.1, max_value=20.0, value=1.1)
    serum_sodium = st.number_input("Serum Sodium", min_value=100, max_value=160, value=137)
    creatinine_phosphokinase = st.number_input("Creatinine Phosphokinase", min_value=1, max_value=10000, value=250)
    platelets = st.number_input("Platelets", min_value=1000, max_value=900000, value=262000)

with col2:
    anaemia = st.selectbox("Anaemia", [0, 1], format_func=lambda x: "Yes" if x == 1 else "No")
    diabetes = st.selectbox("Diabetes", [0, 1], format_func=lambda x: "Yes" if x == 1 else "No")
    high_blood_pressure = st.selectbox("High Blood Pressure", [0, 1], format_func=lambda x: "Yes" if x == 1 else "No")
    smoking = st.selectbox("Smoking", [0, 1], format_func=lambda x: "Yes" if x == 1 else "No")
    sex = st.selectbox("Sex", [0, 1], format_func=lambda x: "Male" if x == 1 else "Female")

if st.button("Predict Risk"):
    patient = pd.DataFrame([[age, anaemia, creatinine_phosphokinase, diabetes,
                              ejection_fraction, high_blood_pressure, platelets,
                              serum_creatinine, serum_sodium, sex, smoking]],
                            columns=X.columns)

    probability = model.predict_proba(patient)[0][1]
    risk_percent = probability * 100

    st.markdown("---")
    st.subheader("Results")
    st.metric("Mortality Risk", f"{risk_percent:.1f}%")

    if risk_percent >= 60:
        st.error("⚠️ HIGH RISK - Immediate medical attention recommended")
    elif risk_percent >= 35:
        st.warning("⚠️ MODERATE RISK - Close monitoring advised")
    else:
        st.success("✅ LOW RISK - Continue regular checkups")

    st.markdown("---")
    st.caption("⚠️ This tool is for research purposes only and is not a substitute for professional medical advice.")
