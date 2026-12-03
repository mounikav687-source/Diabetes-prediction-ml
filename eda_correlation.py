import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load the dataset
# Keep diabetes_prediction_dataset.csv inside the "dataset" folder.
df = pd.read_csv("dataset/diabetes_prediction_dataset.csv")

# Select numerical columns and the binary target.
# Gender and smoking_history are categorical text columns,
# so they are not included in this Pearson correlation analysis.
numeric_columns = [
    "age",
    "hypertension",
    "heart_disease",
    "bmi",
    "HbA1c_level",
    "blood_glucose_level",
    "diabetes"
]

numeric_df = df[numeric_columns]

# Calculate correlation matrix
correlation_matrix = numeric_df.corr(method="pearson")

print("\nCorrelation matrix:")
print(correlation_matrix.round(3))

# Show correlations with the target column
print("\nCorrelation with diabetes:")
print(
    correlation_matrix["diabetes"]
    .drop("diabetes")
    .sort_values(ascending=False)
    .round(3)
)

# Draw correlation heatmap
plt.figure(figsize=(10, 7))
sns.heatmap(
    correlation_matrix,
    annot=True,
    cmap="coolwarm",
    fmt=".2f",
    linewidths=0.5
)

plt.title("Correlation Heatmap - Diabetes Prediction Dataset")
plt.tight_layout()
plt.show()
