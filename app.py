import streamlit as st
import pickle
import numpy as np
import os

# Set page configuration
st.set_page_config(page_title="Loan Approval Predictor", layout="centered", page_icon="🏦")

# Load Models
@st.cache_resource
def load_models():
    model_path = "loan_knn_model.pkl"
    scaler_path = "scaler.pkl"
    
    if os.path.exists(model_path) and os.path.exists(scaler_path):
        with open(model_path, "rb") as f:
            model = pickle.load(f)
        with open(scaler_path, "rb") as f:
            scaler = pickle.load(f)
        return model, scaler
    else:
        st.error("Model files not found! Please run train.py first to generate the model and scaler.")
        st.stop()

# Initialize models
model, scaler = load_models()

# App Header
st.title("🏦 Advanced Loan Approval Prediction System")
st.markdown("""
Welcome to the intelligent Loan Approval System powered by K-Nearest Neighbors (KNN).
Fill out the applicant details below to instantly predict whether the loan will be **Approved** or **Rejected**.
""")
st.divider()

# Input Forms
st.header("📋 Applicant Details")

col1, col2 = st.columns(2)

with col1:
    no_of_dependents = st.number_input("Number of Dependents", min_value=0, max_value=15, value=0, step=1)
    education = st.selectbox("Education Level", options=["Graduate", "Not Graduate"])
    self_employed = st.selectbox("Self Employed?", options=["Yes", "No"], index=1)
    cibil_score = st.slider("CIBIL Score", min_value=300, max_value=900, value=750, step=1)
    
with col2:
    income_annum = st.number_input("Annual Income (₹)", min_value=0, value=1500000, step=100000)
    loan_amount = st.number_input("Requested Loan Amount (₹)", min_value=100000, value=5000000, step=100000)
    loan_term = st.slider("Loan Term (Months)", min_value=6, max_value=360, value=120, step=6)

st.subheader("💰 Asset Valuations")

col3, col4 = st.columns(2)

with col3:
    residential_assets_value = st.number_input("Residential Assets Value (₹)", min_value=0, value=2500000, step=100000)
    commercial_assets_value = st.number_input("Commercial Assets Value (₹)", min_value=0, value=500000, step=100000)

with col4:
    luxury_assets_value = st.number_input("Luxury Assets Value (₹)", min_value=0, value=800000, step=100000)
    bank_asset_value = st.number_input("Bank Asset Value (₹)", min_value=0, value=1200000, step=100000)

st.divider()

# Predict Action
if st.button("🔍 Predict Loan Status", use_container_width=True, type="primary"):
    
    # Preprocess Inputs for the Model
    # Note: LabelEncoder mappings from train notebook
    # Education: "Graduate" -> 0, "Not Graduate" -> 1
    # Self Employed: "No" -> 0, "Yes" -> 1
    
    edu_encoded = 0 if education == "Graduate" else 1
    emp_encoded = 1 if self_employed == "Yes" else 0
    
    # Package into feature list
    features = [
        no_of_dependents,
        edu_encoded,
        emp_encoded,
        income_annum,
        loan_amount,
        loan_term,
        cibil_score,
        residential_assets_value,
        commercial_assets_value,
        luxury_assets_value,
        bank_asset_value
    ]
    
    try:
        # Scale features
        features_scaled = scaler.transform([features])
        
        # Predict status (0 = Approved, 1 = Rejected)
        prediction = model.predict(features_scaled)[0]
        
        # Display Results
        if prediction == 0:
            st.success("🎉 **Loan Approved!**")
            st.balloons()
            st.markdown("Based on the provided profiles and our KNN model, this loan application meets the approval criteria.")
        else:
            st.error("🚫 **Loan Rejected!**")
            st.markdown("Based on the provided profiles and our KNN model, this loan application is classified as high-risk and has been rejected.")
            
    except Exception as e:
        st.error(f"An error occurred during prediction: {e}")

# Footer
st.markdown("---")
st.caption("Developed using Streamlit & Scikit-learn (K-Nearest Neighbors Algorithm).")
