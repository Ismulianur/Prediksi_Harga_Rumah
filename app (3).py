import streamlit as st
import pandas as pd
import numpy as np
import pickle

# Set page title
st.set_page_config(page_title="House Price Predictor", layout="centered")

# Load Scaler and Model
def load_resources():
    with open('scaler.pkl', 'rb') as f_scaler:
        scaler = pickle.load(f_scaler)
    with open('linear_regression_model.pkl', 'rb') as f_model:
        model = pickle.load(f_model)
    return scaler, model

try:
    scaler, model = load_resources()

    st.title("🏠 House Price Prediction App")
    st.write("Aplikasi ini memprediksi harga rumah berdasarkan spesifikasi properti menggunakan model Machine Learning.")

    st.divider()

    # Input features from User
    st.header("Masukkan Spesifikasi Rumah:")
    
    col1, col2 = st.columns(2)
    
    with col1:
        sq_footage = st.number_input("Square Footage (Luas Bangunan)", min_value=100, max_value=10000, value=2500)
        bedrooms = st.number_input("Jumlah Kamar Tidur", min_value=1, max_value=10, value=3)
        bathrooms = st.number_input("Jumlah Kamar Mandi", min_value=1, max_value=10, value=2)
        year_built = st.number_input("Tahun Dibangun", min_value=1800, max_value=2024, value=2010)

    with col2:
        lot_size = st.number_input("Lot Size (Luas Tanah)", min_value=0.1, max_value=10.0, value=2.5)
        garage_size = st.number_input("Ukuran Garasi (Kapasitas Mobil)", min_value=0, max_value=5, value=2)
        quality = st.slider("Neighborhood Quality (1-10)", min_value=1, max_value=10, value=8)

    # Prediction Process
    if st.button("Prediksi Harga"):
        # Prepare input data
        input_data = pd.DataFrame([{
            'Square_Footage': sq_footage,
            'Num_Bedrooms': bedrooms,
            'Num_Bathrooms': bathrooms,
            'Year_Built': year_built,
            'Lot_Size': lot_size,
            'Garage_Size': garage_size,
            'Neighborhood_Quality': quality
        }])

        # Scaling (Label Encoding tidak digunakan karena fitur original numerik)
        input_scaled = scaler.transform(input_data)

        # Predict
        prediction = model.predict(input_scaled)

        # Display result
        st.success(f"### Estimasi Harga Rumah: ${prediction[0]:,.2f}")
        st.balloons()

except FileNotFoundError:
    st.error("Resource Error: File 'scaler.pkl' atau 'linear_regression_model.pkl' tidak ditemukan. Pastikan Anda sudah mengekspor model di notebook.")
