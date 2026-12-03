
import pandas as pd

# Load cleaned dataset
df = pd.read_csv("dataset/diabetes_cleaned.csv")

print("Before Encoding:")
print(df.head())

# Convert categorical columns using One-Hot Encoding
df = pd.get_dummies(
    df,
    columns=["gender", "smoking_history"],
    dtype=int
)

print("\nAfter Encoding:")
print(df.head())

print("\nNew Dataset Shape:", df.shape)

print("\nNew Column Names:")
print(df.columns)

# Save encoded dataset
df.to_csv("dataset/diabetes_encoded.csv", index=False)

print("\nEncoding Completed Successfully!")
