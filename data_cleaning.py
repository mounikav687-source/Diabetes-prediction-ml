
import pandas as pd

# 1. Load original dataset
df = pd.read_csv("dataset/diabetes_prediction_dataset.csv")

print("Original Dataset Shape:", df.shape)

# 2. Check missing values
print("\nMissing Values:")
print(df.isnull().sum())

# 3. Check duplicate records
print("\nDuplicate Records:", df.duplicated().sum())

# 4. Remove duplicate records
df = df.drop_duplicates()

# Reset index
df = df.reset_index(drop=True)

print("\nAfter Removing Duplicates:")
print("New Dataset Shape:", df.shape)

# 5. Remove extra spaces from text columns
text_columns = df.select_dtypes(include="str").columns

for column in text_columns:
    df[column] = df[column].str.strip()

# 6. Check missing values again
print("\nMissing Values After Cleaning:")
print(df.isnull().sum())

# 7. Check remaining duplicates
print("\nRemaining Duplicates:", df.duplicated().sum())

# 8. Save cleaned dataset
df.to_csv("dataset/diabetes_cleaned.csv", index=False)

print("\nData Cleaning Completed Successfully!")

print("Cleaned Dataset Shape:", df.shape)
