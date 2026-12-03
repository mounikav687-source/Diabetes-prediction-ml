import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load the dataset
# Keep diabetes_prediction_dataset.csv inside the "dataset" folder.
df = pd.read_csv("dataset/diabetes_prediction_dataset.csv")

# Set a consistent graph style
sns.set_style("whitegrid")

# -----------------------------
# 1. Gender vs Diabetes
# -----------------------------
plt.figure(figsize=(7, 4))
sns.countplot(data=df, x="gender", hue="diabetes")
plt.title("Gender vs Diabetes")
plt.xlabel("Gender")
plt.ylabel("Count")
plt.tight_layout()
plt.show()

# -----------------------------
# 2. Age vs Diabetes
# -----------------------------
plt.figure(figsize=(7, 4))
sns.boxplot(data=df, x="diabetes", y="age")
plt.title("Age vs Diabetes")
plt.xlabel("Diabetes (0 = No, 1 = Yes)")
plt.ylabel("Age")
plt.tight_layout()
plt.show()

# -----------------------------
# 3. BMI vs Diabetes
# -----------------------------
plt.figure(figsize=(7, 4))
sns.boxplot(data=df, x="diabetes", y="bmi")
plt.title("BMI vs Diabetes")
plt.xlabel("Diabetes (0 = No, 1 = Yes)")
plt.ylabel("BMI")
plt.tight_layout()
plt.show()

# -----------------------------
# 4. Smoking History vs Diabetes
# -----------------------------
plt.figure(figsize=(9, 4))
sns.countplot(data=df, x="smoking_history", hue="diabetes")
plt.title("Smoking History vs Diabetes")
plt.xlabel("Smoking History")
plt.ylabel("Count")
plt.xticks(rotation=30)
plt.tight_layout()
plt.show()

# -----------------------------
# 5. HbA1c Level vs Diabetes
# -----------------------------
plt.figure(figsize=(7, 4))
sns.boxplot(data=df, x="diabetes", y="HbA1c_level")
plt.title("HbA1c Level vs Diabetes")
plt.xlabel("Diabetes (0 = No, 1 = Yes)")
plt.ylabel("HbA1c Level")
plt.tight_layout()
plt.show()

# -----------------------------
# 6. Blood Glucose Level vs Diabetes
# -----------------------------
plt.figure(figsize=(7, 4))
sns.boxplot(data=df, x="diabetes", y="blood_glucose_level")
plt.title("Blood Glucose Level vs Diabetes")
plt.xlabel("Diabetes (0 = No, 1 = Yes)")
plt.ylabel("Blood Glucose Level")
plt.tight_layout()
plt.show()

# -----------------------------
# 7. Compare average numeric values by diabetes group
# -----------------------------
print("\nAverage numerical values by diabetes group:")
print(df.groupby("diabetes")[["age", "bmi", "HbA1c_level", "blood_glucose_level"]].mean())

# -----------------------------
# 8. Diabetes rate by categorical group
# -----------------------------
print("\nDiabetes rate by gender:")
print(df.groupby("gender")["diabetes"].mean().sort_values(ascending=False))

print("\nDiabetes rate by smoking history:")
print(df.groupby("smoking_history")["diabetes"].mean().sort_values(ascending=False))
