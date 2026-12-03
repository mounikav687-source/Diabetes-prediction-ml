
import streamlit as st
import requests

# Page configuration
st.set_page_config(
    page_title="Diabetes Prediction System",
    page_icon="🩺",
    layout="centered"
)

# Custom CSS
st.markdown("""
<style>
.stApp {
    background-color: #f0f5fa;
}
.stApp h1,
.stApp h2,
.stApp h3,
.stApp [data-testid="stWidgetLabel"],
.stApp [data-testid="stWidgetLabel"] p {
    color: #263238 !important;
}
.main-title {
    text-align: center;
    color: #154360;
    font-size: 35px;
    font-weight: bold;
}
.subtitle {
    text-align: center;
    color: #566573;
    font-size: 17px;
}
</style>
""", unsafe_allow_html=True)

# Title
st.markdown(
    '<div class="main-title">🩺 Diabetes Prediction System</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">Enter your details to get a machine learning prediction</div>',
    unsafe_allow_html=True
)

st.divider()

# User input
st.subheader("Personal Information")

gender = st.selectbox(
    "Gender",
    ["Female", "Male", "Other"]
)

age = st.number_input(
    "Age",
    min_value=0.0,
    max_value=100.0,
    value=30.0
)

st.subheader("Health Information")

hypertension = st.selectbox(
    "Do you have hypertension?",
    [0, 1],
    format_func=lambda x: "Yes" if x == 1 else "No"
)

heart_disease = st.selectbox(
    "Do you have heart disease?",
    [0, 1],
    format_func=lambda x: "Yes" if x == 1 else "No"
)

smoking_history = st.selectbox(
    "Smoking History",
    [
        "never",
        "No Info",
        "current",
        "former",
        "ever",
        "not current"
    ]
)

bmi = st.number_input(
    "BMI",
    min_value=10.0,
    max_value=100.0,
    value=25.0
)

hba1c = st.number_input(
    "HbA1c Level",
    min_value=3.0,
    max_value=20.0,
    value=5.5
)

blood_glucose = st.number_input(
    "Blood Glucose Level",
    min_value=50.0,
    max_value=500.0,
    value=100.0
)

st.divider()

# Prediction button
if st.button("Predict Diabetes", use_container_width=True):

    input_data = {
        "gender": gender,
        "age": age,
        "hypertension": hypertension,
        "heart_disease": heart_disease,
        "smoking_history": smoking_history,
        "bmi": bmi,
        "HbA1c_level": hba1c,
        "blood_glucose_level": blood_glucose
    }

    try:
        response = requests.post(
            "http://127.0.0.1:8000/predict",
            json=input_data,
            timeout=30
        )

        response.raise_for_status()
        result = response.json()

        st.subheader("Prediction Result")

        if result["prediction"] == 1:
            st.error("⚠️ Diabetes Detected")
        else:
            st.success("✅ No Diabetes Detected")

        st.write(
            "Model probability:",
            str(result["probability"]) + "%"
        )

    except requests.exceptions.ConnectionError:
        st.error("Backend is not running. Please start FastAPI first.")

    except requests.exceptions.RequestException as error:
        st.error(f"API error: {error}")

# Disclaimer
st.divider()

st.caption(
    "Disclaimer: This application is for educational purposes only. "
    "It does not provide a medical diagnosis."
)
