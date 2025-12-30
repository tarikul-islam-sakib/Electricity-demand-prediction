import streamlit as st
import pandas as pd
import joblib

st.set_page_config(page_title="System Load Predictor", layout="wide")
st.title("⚡ System Load (EA) Prediction")

# -------------------------
# Load Model & Features
# -------------------------
@st.cache_resource
def load_model():
    model = joblib.load("model.pkl")
    features = joblib.load("features.pkl")
    return model, features

model, features = load_model()

# -------------------------
# Sidebar Inputs
# -------------------------
st.sidebar.header("🔧 Input Features")

user_input = {}
for feature in features:
    user_input[feature] = st.sidebar.number_input(
        feature, value=0.0
    )

input_df = pd.DataFrame([user_input])

# -------------------------
# Prediction
# -------------------------
if st.sidebar.button("Predict Load"):
    prediction = model.predict(input_df)[0]
    st.success(f"🔮 Predicted System Load (EA): {prediction:.2f} MW")
