import streamlit as st
import pandas as pd
import numpy as np
import joblib

kmeans_model = joblib.load('customer_segmentation_kmeans_model.pkl')
scaler = joblib.load('customer_segmentation_scaler.pkl')

st.title("Customer Segmentation Analysis")
st.write("Enter customer details to predict their segment:")

age = st.number_input("Age", min_value=18, max_value=100, value=30)
income = st.number_input("Income", min_value=0, value=50000, max_value=2000000)
total_spending = st.number_input("Total Spending", min_value=0, value=1000,max_value=5000)
num_web_purchases = st.number_input("Number of Web Purchases", min_value=0, value=5, max_value=100)
num_store_purchases = st.number_input("Number of Store Purchases", min_value=0, value=3, max_value=100)
num_web_visits_month = st.number_input("Number of Web Visits per Month", min_value=0, value=3, max_value=50)
recency = st.number_input("Recency (days since last purchase)", min_value=0,   value=30, max_value=365)

input_data =  pd.DataFrame({
    'Age': [age],
    'Income': [income],
    'Total_Spending': [total_spending],
    'NumWebPurchases': [num_web_purchases],
    'NumStorePurchases': [num_store_purchases],
    'NumWebVisitsMonth': [num_web_visits_month],
    'Recency': [recency]
})

input_scaled = scaler.transform(input_data)

if st.button("Predict Segment"):
    segment = kmeans_model.predict(input_scaled)[0]
    st.success(f"The customer belongs to Segment {segment}")    