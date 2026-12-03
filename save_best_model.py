
import pandas as pd
import joblib
import os

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from imblearn.over_sampling import RandomOverSampler

# Load dataset
data = pd.read_csv("dataset/diabetes_encoded.csv")

# Separate features and target
X = data.drop("diabetes", axis=1)
y = data["diabetes"]

# Save feature column names
feature_columns = X.columns.tolist()

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Feature scaling
numeric_columns = [
    "age",
    "bmi",
    "HbA1c_level",
    "blood_glucose_level"
]

scaler = StandardScaler()

X_train = X_train.copy()

X_train[numeric_columns] = scaler.fit_transform(
    X_train[numeric_columns]
)

# Handle class imbalance
ros = RandomOverSampler(random_state=42)

X_train_resampled, y_train_resampled = ros.fit_resample(
    X_train,
    y_train
)

# Create Random Forest model
model = RandomForestClassifier(
    n_estimators=100,
    random_state=42,
    n_jobs=-1
)

# Train model
model.fit(X_train_resampled, y_train_resampled)

# Create models folder
os.makedirs("models", exist_ok=True)

# Save model and preprocessing information
joblib.dump(
    {
        "model": model,
        "scaler": scaler,
        "numeric_columns": numeric_columns,
        "feature_columns": feature_columns
    },
    "models/diabetes_model.pkl"
)

print("Best Model: Random Forest")
print("Model Saved Successfully!")
print("Saved Location: models/diabetes_model.pkl")
