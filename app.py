import streamlit as st
import pandas as pd
import numpy as np
import joblib

model = joblib.load("models/imu_model.pkl")

st.title("📱 IMU Motion Shape Classifier")
st.write("Circle • Square • Triangle — Using ML + Quaternion Simulation")

uploaded = st.file_uploader("Upload IMU CSV", type=["csv"])

if uploaded:
    df = pd.read_csv(uploaded)

    acc = df[['ax','ay','az']].values
    gyro = df[['gx','gy','gz']].values

    features = np.array([
        np.mean(acc[:,0]), np.std(acc[:,0]),
        np.mean(acc[:,1]), np.std(acc[:,1]),
        np.mean(acc[:,2]), np.std(acc[:,2]),
        np.mean(gyro[:,0]), np.std(gyro[:,0]),
        np.mean(gyro[:,1]), np.std(gyro[:,1]),
        np.mean(gyro[:,2]), np.std(gyro[:,2]),
    ]).reshape(1, -1)

    pred = model.predict(features)[0]
    st.success(f"Detected Shape: **{pred}**")
