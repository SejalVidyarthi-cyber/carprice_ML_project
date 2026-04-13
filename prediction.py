import streamlit as st
import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LinearRegression

import warnings
warnings.filterwarnings('ignore')

st.set_page_config(page_title="Car Price Prediction", page_icon="🚗", layout="centered")

@st.cache_resource
def load_and_train_model():
    # Load data
    df = pd.read_csv("car data.csv")
    df = df.dropna()
    
    # Store encoders
    encoders = {}
    for col in df.select_dtypes(include=['object']).columns:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col])
        encoders[col] = le
        
    X = df.drop("Selling_Price", axis=1)
    y = df["Selling_Price"]
    
    # Train model
    model = LinearRegression()
    model.fit(X, y)
    
    # Also return the original dataset to get dropdown options
    original_df = pd.read_csv("car data.csv").dropna()
    
    return model, encoders, original_df, X.columns.tolist()

try:
    model, encoders, original_df, x_columns = load_and_train_model()
except FileNotFoundError:
    st.error("Please ensure 'car data.csv' is in the same directory as the app.")
    st.stop()

st.title("🚗 Car Price Prediction App")
st.write("Enter the details of the car to predict its selling price.")

with st.form("prediction_form"):
    st.subheader("Car Details")
    
    col1, col2 = st.columns(2)
    
    with col1:
        car_names = original_df['Car_Name'].unique().tolist()
        car_name = st.selectbox("Car Name", options=car_names)
        
        year = st.number_input("Year", min_value=1990, max_value=2024, value=2015, step=1)
        
        present_price = st.number_input("Present Price (in Lakhs)", min_value=0.0, max_value=100.0, value=5.5)
        
        driven_kms = st.number_input("Driven Kilometers", min_value=0, max_value=500000, value=40000, step=1000)
        
    with col2:
        fuel_types = original_df['Fuel_Type'].unique().tolist()
        fuel_type = st.selectbox("Fuel Type", options=fuel_types)
        
        selling_types = original_df['Selling_type'].unique().tolist()
        selling_type = st.selectbox("Selling Type", options=selling_types)
        
        transmissions = original_df['Transmission'].unique().tolist()
        transmission = st.selectbox("Transmission", options=transmissions)
        
        owners = original_df['Owner'].unique().tolist()
        owner = st.selectbox("Owner (0 = First Owner, 1 = Second, etc.)", options=owners)
        
    submit_button = st.form_submit_button(label="Predict Price")

if submit_button:
    # Prepare input data
    input_data = pd.DataFrame({
        'Car_Name': [car_name],
        'Year': [year],
        'Present_Price': [present_price],
        'Driven_kms': [driven_kms],
        'Fuel_Type': [fuel_type],
        'Selling_type': [selling_type],
        'Transmission': [transmission],
        'Owner': [owner]
    })
    
    # Ensure correct column order
    input_data = input_data[x_columns]
    
    # Encode categorical features
    for col in encoders.keys():
        input_data[col] = encoders[col].transform(input_data[col])
        
    # Predict
    prediction = model.predict(input_data)[0]
    
    # Display Result
    if prediction < 0:
        prediction = 0
    st.success(f"Predicted Selling Price: **₹ {prediction:.2f} Lakhs**")
