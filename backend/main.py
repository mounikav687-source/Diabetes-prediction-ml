
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import pandas as pd
import joblib

# Create FastAPI application
app = FastAPI(title="Diabetes Prediction API")

# Allow frontend connections
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load saved model
saved_data = joblib.load("models/diabetes_model.pkl")

model = saved_data["model"]
scaler = saved_data["scaler"]
numeric_columns = saved_data["numeric_columns"]
feature_columns = saved_data["feature_columns"]


# Input data format
class DiabetesInput(BaseModel):
    gender: str
    age: float
    hypertension: int
    heart_disease: int
    smoking_history: str
    bmi: float
    HbA1c_level: float
    blood_glucose_level: float


# Home route
@app.get("/")
def home():
    return {"message": "Diabetes Prediction API is running!"}


# Prediction route
@app.post("/predict")
def predict_diabetes(data: DiabetesInput):

    # Convert input into dictionary
    input_data = data.model_dump()

    # Create DataFrame
    input_df = pd.DataFrame([input_data])

    # One-hot encoding
    input_df = pd.get_dummies(
        input_df,
        columns=["gender", "smoking_history"]
    )

    # Add missing columns
    input_df = input_df.reindex(
        columns=feature_columns,
        fill_value=0
    )

    # Apply saved scaler
    input_df[numeric_columns] = scaler.transform(
        input_df[numeric_columns]
    )

    # Predict
    prediction = model.predict(input_df)[0]
    probability = model.predict_proba(input_df)[0][1]

    if prediction == 1:
        result = "Diabetes Detected"
    else:
        result = "No Diabetes Detected"

    return {
        "prediction": int(prediction),
        "result": result,
        "probability": round(float(probability) * 100, 2)
    }
