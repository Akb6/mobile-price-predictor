# app.py
# Mobile Phone Price Prediction Web App
# Author: ML Intern
# October 2025

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import config

# Page setup
st.set_page_config(
    page_title="Phone Price Predictor",
    page_icon="📱",
    layout="wide"
)

# Load model function
@st.cache_resource
def load_model():
    try:
        model = joblib.load('models/phone_price_model.pkl')
        return model
    except:
        return None

# Main app
st.title("📱 Mobile Phone Price Predictor")
st.markdown("*Predict if your phone will be Low, Medium, High, or Very High priced!*")
st.markdown("---")

# Load model
model = load_model()
if model is None:
    st.error("Model not found! Please run train_model.py first.")
    st.stop()

# Sidebar info
st.sidebar.header("About This App")
st.sidebar.info("""
This app predicts mobile phone prices using machine learning!
Just enter the phone specs and get an instant prediction.

Built during my ML internship
""")

st.sidebar.header("How It Works")
st.sidebar.markdown("""
1. Enter phone specifications
2. Click Predict Price Range
3. See if it's Low/Medium/High/Very High!

The model uses Random Forest algorithm with 20 features.
""")

# Main input form
st.header("Enter Phone Specifications")

# Create two columns for inputs
col1, col2 = st.columns(2)

with col1:
    st.subheader("Performance Specs")
    battery_power = st.number_input("Battery Power (mAh)", min_value=500, max_value=2000, value=1500)
    ram = st.number_input("RAM (MB)", min_value=256, max_value=4000, value=2000)
    clock_speed = st.number_input("Clock Speed (GHz)", min_value=0.5, max_value=3.0, value=1.5, step=0.1)
    n_cores = st.number_input("Number of Cores", min_value=1, max_value=8, value=4)
    int_memory = st.number_input("Internal Memory (GB)", min_value=2, max_value=64, value=16)

    st.subheader("Camera")
    pc = st.number_input("Primary Camera (MP)", min_value=0, max_value=20, value=8)
    fc = st.number_input("Front Camera (MP)", min_value=0, max_value=19, value=5)

    st.subheader("Display")
    px_height = st.number_input("Pixel Height", min_value=0, max_value=1960, value=1280)
    px_width = st.number_input("Pixel Width", min_value=0, max_value=1998, value=720)
    sc_h = st.number_input("Screen Height (cm)", min_value=5.0, max_value=20.0, value=12.0)
    sc_w = st.number_input("Screen Width (cm)", min_value=0.0, max_value=18.0, value=6.0)

with col2:
    st.subheader("Features")
    blue = st.selectbox("Bluetooth", ["No", "Yes"])
    dual_sim = st.selectbox("Dual SIM", ["No", "Yes"])
    four_g = st.selectbox("4G Support", ["No", "Yes"])
    three_g = st.selectbox("3G Support", ["No", "Yes"])
    touch_screen = st.selectbox("Touch Screen", ["No", "Yes"])
    wifi = st.selectbox("WiFi", ["No", "Yes"])

    st.subheader("Physical")
    mobile_wt = st.number_input("Weight (grams)", min_value=80, max_value=200, value=140)
    m_dep = st.number_input("Depth (cm)", min_value=0.1, max_value=1.0, value=0.7)
    talk_time = st.number_input("Talk Time (hours)", min_value=2, max_value=20, value=10)

# Convert Yes/No to 1/0
blue_val = 1 if blue == "Yes" else 0
dual_sim_val = 1 if dual_sim == "Yes" else 0
four_g_val = 1 if four_g == "Yes" else 0
three_g_val = 1 if three_g == "Yes" else 0
touch_screen_val = 1 if touch_screen == "Yes" else 0
wifi_val = 1 if wifi == "Yes" else 0

st.markdown("---")

# Predict button
if st.button("Predict Price Range", type="primary", use_container_width=True):

    # Prepare input data in correct order
    input_data = np.array([[
        battery_power, blue_val, clock_speed, dual_sim_val, fc, four_g_val,
        int_memory, m_dep, mobile_wt, n_cores, pc, px_height, px_width,
        ram, sc_h, sc_w, talk_time, three_g_val, touch_screen_val, wifi_val
    ]])

    # Make prediction
    with st.spinner("Predicting..."):
        prediction = model.predict(input_data)[0]
        prediction_proba = model.predict_proba(input_data)[0]

    # Display results
    st.markdown("---")
    st.header("Prediction Results")

    # Show prediction
    price_range = config.CLASS_NAMES[prediction]
    confidence = prediction_proba[prediction] * 100

    # Color based on price range
    if prediction == 0:  # Low
        st.success(f"Predicted Price Range: {price_range}")
    elif prediction == 1:  # Medium
        st.info(f"Predicted Price Range: {price_range}")
    elif prediction == 2:  # High
        st.warning(f"Predicted Price Range: {price_range}")
    else:  # Very High
        st.error(f"Predicted Price Range: {price_range}")

    # Show confidence
    st.write(f"Confidence: {confidence:.1f}%")

    # Show probabilities for all classes
    st.subheader("All Class Probabilities")
    prob_df = pd.DataFrame({
        'Price Range': config.CLASS_NAMES,
        'Probability': [f"{prob*100:.1f}%" for prob in prediction_proba]
    })
    st.dataframe(prob_df, use_container_width=True)

    # Insights based on specs
    st.subheader("Insights")
    insights = []

    if ram >= 3000:
        insights.append("High RAM usually means higher price!")
    if battery_power >= 1800:
        insights.append("Great battery capacity!")
    if pc >= 12:
        insights.append("Excellent camera quality!")
    if four_g_val and wifi_val:
        insights.append("Full connectivity features!")
    if touch_screen_val:
        insights.append("Touch screen adds value!")

    if insights:
        for insight in insights:
            st.write(f"• {insight}")
    else:
        st.write("• This phone has basic specifications")

# Footer
st.markdown("---")
st.markdown("""
**Mobile Phone Price Predictor v1.0**  
*Built with Streamlit during ML Internship*

**Disclaimer:** This is a machine learning model for educational purposes.  
Actual prices may vary based on brand, market conditions, and other factors.
""")

# Show model info in sidebar
if st.sidebar.checkbox("Show Model Info"):
    st.sidebar.subheader("Model Details")
    st.sidebar.write("**Algorithm:** Random Forest")
    st.sidebar.write("**Features Used:** 20")
    st.sidebar.write("**Classes:** 4 price ranges")
    st.sidebar.write("**Training Accuracy:** ~87%")
