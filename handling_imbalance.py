
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import RandomOverSampler

# Load dataset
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

# Feature scaling
numeric_columns = [
    "age",
    "bmi",
    "HbA1c_level",
    "blood_glucose_level"
]

scaler = StandardScaler()

X_train[numeric_columns] = scaler.fit_transform(
    X_train[numeric_columns]
)

X_test[numeric_columns] = scaler.transform(
    X_test[numeric_columns]
)

# Display class distribution before sampling
print("Before Oversampling:")
print(y_train.value_counts())

# Apply Random Oversampling
ros = RandomOverSampler(random_state=42)

X_train_resampled, y_train_resampled = ros.fit_resample(
    X_train,
    y_train
)

# Display class distribution after sampling
print("\nAfter Oversampling:")
print(y_train_resampled.value_counts())

print("\nOriginal Training Shape:", X_train.shape)
print("Resampled Training Shape:", X_train_resampled.shape)

print("\nClass Imbalance Handling Completed Successfully!")
