import pandas as pd
import numpy as np

print("Starting the advanced harmonization process...")

# --- Load all datasets ---
try:
    heart_df = pd.read_csv('heart.csv')
    diabetes_df = pd.read_csv('diabetes.csv')
    liver_df = pd.read_csv('indian_liver_patient.csv')
    cirrhosis_df = pd.read_csv('cirrhosis.csv')
    kidney_df = pd.read_csv('Chronic_Kidney_disease.csv')
    print("All datasets loaded successfully.")
except FileNotFoundError as e:
    print(f"Error: {e}. Make sure all required CSV files are in the folder.")
    exit()

# --- Process each dataset to extract relevant clinical features ---

# 1. Heart Disease
heart_df['Disease'] = 'Heart Disease'
# Unify BP column name, 'trestbps' is resting blood pressure
heart_df.rename(columns={'age': 'Age', 'sex': 'Sex', 'trestbps': 'BloodPressure', 'chol': 'Cholesterol', 'thalach': 'MaxHeartRate'}, inplace=True)
heart_df['Sex'] = heart_df['Sex'].map({1: 'Male', 0: 'Female'})
heart_final = heart_df[['Age', 'Sex', 'BloodPressure', 'Cholesterol', 'MaxHeartRate', 'Disease']]

# 2. Diabetes
diabetes_df['Disease'] = 'Diabetes'
diabetes_df['Sex'] = None # No sex data in this dataset
diabetes_final = diabetes_df[['Age', 'Sex', 'BloodPressure', 'Glucose', 'BMI', 'Disease']]

# 3. Liver Disease
liver_df = liver_df.dropna() # Drop rows with any missing values for simplicity
liver_df['Disease'] = 'Liver Disease'
liver_df.rename(columns={'Gender': 'Sex', 'Total_Bilirubin': 'Bilirubin', 'Alamine_Aminotransferase': 'Alamine_ALT'}, inplace=True)
liver_final = liver_df[['Age', 'Sex', 'Albumin', 'Bilirubin', 'Alamine_ALT', 'Disease']]

# 4. Cirrhosis
cirrhosis_df = cirrhosis_df.dropna(subset=['Age', 'Sex', 'Bilirubin', 'Cholesterol', 'Albumin', 'Copper', 'Stage'])
cirrhosis_df['Disease'] = 'Cirrhosis'
cirrhosis_df['Age'] = cirrhosis_df['Age'] / 365 # Age is in days
cirrhosis_df['Sex'] = cirrhosis_df['Sex'].map({'M': 'Male', 'F': 'Female'})
cirrhosis_final = cirrhosis_df[['Age', 'Sex', 'Bilirubin', 'Cholesterol', 'Albumin', 'Copper', 'Stage', 'Disease']]

# 5. Kidney Disease
kidney_df.replace('?', np.nan, inplace=True)
kidney_df.dropna(subset=['age', 'bp', 'sg', 'hemo', 'classification'], inplace=True)
kidney_df = kidney_df[kidney_df['classification'] == 'ckd']
kidney_df['Disease'] = 'Chronic Kidney Disease'
# Convert columns to numeric after cleaning
for col in ['age', 'bp', 'sg', 'hemo']:
    kidney_df[col] = pd.to_numeric(kidney_df[col], errors='coerce')
kidney_df.rename(columns={'age': 'Age', 'bp': 'BloodPressure', 'sg': 'SpecificGravity', 'hemo': 'Hemoglobin'}, inplace=True)
kidney_df['Sex'] = None
kidney_final = kidney_df[['Age', 'Sex', 'BloodPressure', 'SpecificGravity', 'Hemoglobin', 'Disease']]

# --- Combine all datasets into one wide DataFrame ---
# pd.concat will automatically create NaNs for missing columns
merged_df = pd.concat([heart_final, diabetes_final, liver_final, cirrhosis_final, kidney_final], ignore_index=True, sort=False)
print("Datasets merged into a wide format.")

# --- Handle Missing Values with Imputation ---
# Encode Sex before imputation
merged_df['Sex'] = merged_df['Sex'].map({'Male': 1, 'Female': 0})
merged_df['Sex'].fillna(merged_df['Sex'].mode()[0], inplace=True) # Fill missing Sex with the mode (most common)

# Get all numeric columns (except Age and Sex which are handled)
numeric_cols = merged_df.select_dtypes(include=np.number).columns.drop(['Age', 'Sex'])

# Impute missing values with the mean of each column
for col in numeric_cols:
    merged_df[col].fillna(merged_df[col].mean(), inplace=True)

print("Missing values filled using mean imputation.")

# --- Save the final dataset ---
output_filename = 'medical_report_dataset.csv'
merged_df.to_csv(output_filename, index=False)

print(f"\nSuccess! Final dataset saved as '{output_filename}'")
print("\nDataset Info:")
merged_df.info()
print("\nDisease Distribution:")
print(merged_df['Disease'].value_counts())