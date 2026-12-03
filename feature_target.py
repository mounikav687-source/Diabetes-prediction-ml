
import pandas as pd

# Load encoded dataset
df = pd.read_csv("dataset/diabetes_encoded.csv")

# Separate features
X = df.drop("diabetes", axis=1)

# Separate target
y = df["diabetes"]

print("Features Shape:", X.shape)
print("Target Shape:", y.shape)

print("\nFeature Columns:")
print(X.columns.tolist())

print("\nTarget Values:")
print(y.value_counts())

print("\nFeature and Target Separation Completed!")
