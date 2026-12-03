
import pandas as pd
from sklearn.model_selection import train_test_split

# Load encoded dataset
data = pd.read_csv("dataset/diabetes_encoded.csv")

# Separate features and target
X = data.drop("diabetes", axis=1)
y = data["diabetes"]

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Display results
print("Training Features:", X_train.shape)
print("Testing Features:", X_test.shape)

print("Training Target:", y_train.shape)
print("Testing Target:", y_test.shape)

print("Train-Test Split Completed Successfully!")
