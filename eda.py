
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Load dataset
df = pd.read_csv("dataset/diabetes_prediction_dataset.csv")

# Display first 5 rows
print(df.head())

# Display last 5 rows
print(df.tail())

# Dataset shape
print("Dataset Shape:", df.shape)

# Column names
print("Columns:", df.columns)

# Dataset information
print(df.info())

# Statistical summary
print(df.describe())

# Check missing values
print(df.isnull().sum())

# Check duplicate values
print("Duplicates:", df.duplicated().sum())

# Categorical columns
categorical_columns = [
    'gender',
    'smoking_history',
    'hypertension',
    'heart_disease',
    'diabetes'
]

# Count values in each categorical column
for column in categorical_columns:
    print("\n", column)
    print(df[column].value_counts())
