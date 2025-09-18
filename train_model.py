import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.preprocessing import LabelEncoder
import joblib # Used for saving the model

# --- Step 1: Load the Harmonized Dataset ---
try:
    df = pd.read_csv('medical_report_dataset.csv')
    print("Harmonized dataset loaded successfully.")
except FileNotFoundError:
    print("Error: 'harmonized_diseases_v2.csv' not found.")
    print("Please make sure it's in the same folder as this script.")
    exit()

# --- Step 2: Prepare Data for Modeling ---

# Separate the features (X) from the target (y)
X = df.drop('Disease', axis=1)
y = df['Disease']

# Encode the 'Sex' column into numbers (0 for Female, 1 for Male)
# We use a dictionary to ensure 'Female' is always 0 and 'Male' is always 1
sex_mapping = {'Female': 0, 'Male': 1}
X['Sex'] = X['Sex'].map(sex_mapping)

# Encode the 'Disease' target column into numbers
le_disease = LabelEncoder()
y_encoded = le_disease.fit_transform(y)

# Split the data into training and testing sets
# 80% for training, 20% for testing
X_train, X_test, y_train, y_test = train_test_split(X, y_encoded, test_size=0.2, random_state=42)

print("\nData has been prepared and split into training and testing sets.")

# --- Step 3: Train the Machine Learning Model ---

# We will use a RandomForestClassifier, which is powerful and great for this task
print("Training the Random Forest model...")
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)
print("Model training complete.")

# --- Step 4: Evaluate the Model ---

# Make predictions on the test data
y_pred = model.predict(X_test)

# Calculate the accuracy
accuracy = accuracy_score(y_test, y_pred)
print(f"\nModel Accuracy: {accuracy * 100:.2f}%")

# Show a detailed report
print("\nClassification Report:")
# We use le_disease.classes_ to show the original disease names instead of numbers
print(classification_report(y_test, y_pred, target_names=le_disease.classes_))

# --- Step 5: Save the Trained Model ---

# Save the model and the label encoder to files for future use
joblib.dump(model, 'medical_report_model.pkl')
joblib.dump(le_disease, 'medical_report_encoder.pkl')
print("\nTrained model and label encoder have been saved to files.")


# --- Step 6: Example of How to Use the Model ---


print("\n--- Example Prediction ---")

# We must provide a value for ALL 14 features the model was trained on.
# For a realistic test, we can provide values for a few known tests
# and provide the average (mean) values for the others, which is what our
# harmonization script did for missing values.
# In a real app, you'd fill in what you know and the app would handle the rest.

new_patient_data = {
    'Age': 55,
    'Sex': 1, # Male: 1, Female: 0
    'BloodPressure': 140,
    'Cholesterol': 230,
    'MaxHeartRate': 150,
    'Glucose': 100,
    'BMI': 25.0,
    'Albumin': 4.0,
    'Bilirubin': 1.1,
    'Alamine_ALT': 30.0,
    'Copper': 50.0,
    'Stage': 3.0,
    'SpecificGravity': 1.020,
    'Hemoglobin': 15.0
}

# Convert the dictionary to a DataFrame
new_patient_df = pd.DataFrame([new_patient_data])

# Ensure the column order is the same as the one used for training
# Get the column order from the training data X
model_columns = X.columns
new_patient_df = new_patient_df[model_columns]


# Use the trained model to make a prediction
prediction_encoded = model.predict(new_patient_df)

# Decode the prediction to get the disease name
predicted_disease = le_disease.inverse_transform(prediction_encoded)

print(f"\nSample Patient Data: {new_patient_data}")
print(f"The model predicts the patient may have: {predicted_disease[0]}")