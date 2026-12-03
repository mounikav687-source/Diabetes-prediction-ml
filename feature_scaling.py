
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# Load encoded dataset
data = pd.read_csv("dataset/diabetes_encoded.csv")

# Separate features and target
X = data.drop("diabetes", axis=1)
y = data["diabetes"]

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Select numerical columns
numeric_columns = [
    "age",
    "bmi",
    "HbA1c_level",
    "blood_glucose_level"
]

# Create StandardScaler
scaler = StandardScaler()

# Fit and transform training data
X_train[numeric_columns] = scaler.fit_transform(
    X_train[numeric_columns]
)

# Transform testing data
X_test[numeric_columns] = scaler.transform(
    X_test[numeric_columns]
)

# Display results
print("Before Scaling:")
print(data[numeric_columns].head())

print("\nAfter Scaling:")
print(X_train[numeric_columns].head())

print("\nFeature Scaling Completed Successfully!")
