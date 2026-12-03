import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load the dataset
# Keep diabetes_prediction_dataset.csv inside the "dataset" folder.
df = pd.read_csv("dataset/diabetes_prediction_dataset.csv")

# -----------------------------
# 1. Categorical column analysis
# -----------------------------
categorical_columns = [
    "gender",
    "smoking_history",
    "hypertension",
    "heart_disease",
    "diabetes"
]

for column in categorical_columns:
    print(f"\nValue counts for {column}:")
    print(df[column].value_counts())

    plt.figure(figsize=(7, 4))
    sns.countplot(data=df, x=column)
    plt.title(f"Distribution of {column}")
    plt.xlabel(column)
    plt.ylabel("Count")
    plt.xticks(rotation=30)
    plt.tight_layout()
    plt.show()

# -----------------------------
# 2. Numerical column analysis
# -----------------------------
numerical_columns = [
    "age",
    "bmi",
    "HbA1c_level",
    "blood_glucose_level"
]

for column in numerical_columns:
    plt.figure(figsize=(7, 4))
    sns.histplot(data=df, x=column, kde=True)
    plt.title(f"Distribution of {column}")
    plt.xlabel(column)
    plt.ylabel("Frequency")
    plt.tight_layout()
    plt.show()
