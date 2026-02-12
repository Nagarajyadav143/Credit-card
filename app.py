import streamlit as st
import pickle
import numpy as np

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="Credit Card Fraud Detection",
    page_icon="💳",
    layout="wide"
)

# ---------------- LOAD MODEL ----------------
model = pickle.load(open("model/fraud_model.pkl", "rb"))

# ---------------- HEADER ----------------
st.markdown(
    """
    <h1 style="text-align:center; color:#1F618D;">
    💳 Credit Card Fraud Detection System
    </h1>
    <p style="text-align:center; font-size:18px;">
    ML-based real-time fraud prediction with user-friendly inputs
    </p>
    <hr>
    """,
    unsafe_allow_html=True
)

# ---------------- SIDEBAR INPUTS ----------------
st.sidebar.header("🧾 Transaction Details")

amount = st.sidebar.number_input("Transaction Amount (₹)", min_value=0.0)
hour = st.sidebar.slider("Transaction Time (Hour of Day)", 0, 23, 12)

transaction_type = st.sidebar.selectbox(
    "Transaction Type",
    ["Online", "Card Swipe", "ATM Withdrawal"]
)

international = st.sidebar.radio(
    "International Transaction?",
    ["No", "Yes"]
)

device = st.sidebar.selectbox(
    "Device Used",
    ["Mobile", "Desktop", "POS Machine"]
)

# ---------------- RISK INDICATORS ----------------
st.sidebar.subheader("⚠️ Risk Indicators (0 = Low, 10 = High)")

spending_risk = st.sidebar.slider("Spending Behavior Risk", 0, 10, 5)
location_risk = st.sidebar.slider("Location Risk", 0, 10, 5)
device_risk = st.sidebar.slider("Device Risk", 0, 10, 5)
velocity_risk = st.sidebar.slider("Transaction Velocity Risk", 0, 10, 5)
time_risk = st.sidebar.slider("Time Anomaly Risk", 0, 10, 5)

# ---------------- FEATURE MAPPING ----------------
"""
MODEL EXPECTS 30 FEATURES:
[Time, V1–V28, Amount]

We generate V-features internally using risk indicators.
"""

# Encode categorical fields
transaction_type_map = {
    "Online": 0.8,
    "Card Swipe": 0.3,
    "ATM Withdrawal": 0.6
}

device_map = {
    "Mobile": 0.7,
    "Desktop": 0.5,
    "POS Machine": 0.2
}

international_val = 1.0 if international == "Yes" else 0.0

# Create synthetic PCA-like features (V1–V28)
risk_values = [
    spending_risk,
    location_risk,
    device_risk,
    velocity_risk,
    time_risk,
    transaction_type_map[transaction_type] * 10,
    device_map[device] * 10,
    international_val * 10
]

# Repeat & trim to get 28 values
v_features = (risk_values * 4)[:28]

# Final feature vector (30 features)
input_features = np.array(
    [hour] + v_features + [amount]
).reshape(1, -1)

# ---------------- MAIN PANEL ----------------
col1, col2 = st.columns([2, 1])

with col1:
    st.subheader("🔍 Prediction Result")
    st.write("Click **Predict Fraud** to analyze the transaction")

with col2:
    st.subheader("ℹ️ Model Info")
    st.info(
        """
        **Algorithm:** Logistic Regression  
        **Input Style:** Abstracted Risk Indicators  
        **Features:** 30 (internal)  
        **Output:** Fraud / Legit
        """
    )

# ---------------- PREDICTION ----------------
if st.sidebar.button("🚀 Predict Fraud"):
    prediction = model.predict(input_features)

    st.markdown("---")

    if prediction[0] == 1:
        st.error(
            "❌ **Fraudulent Transaction Detected**\n\n"
            "⚠️ High-risk patterns found. Transaction should be reviewed or blocked."
        )
    else:
        st.success(
            "✅ **Legitimate Transaction**\n\n"
            "✔️ Transaction appears safe based on behavior analysis."
        )

# ---------------- FOOTER ----------------
st.markdown(
    """
    <hr>
    <p style="text-align:center; color:gray;">
    Built with Machine Learning & Streamlit | Fraud Detection Demo
    </p>
    """,
    unsafe_allow_html=True
)
