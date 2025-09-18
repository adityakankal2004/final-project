from flask import Flask, request, jsonify, render_template
import joblib
import pandas as pd
import numpy as np

# Initialize the Flask application
app = Flask(__name__)

# --- Load the Model, Encoder, and Columns ---
try:
    # Load the new model and encoder you created
    model = joblib.load('medical_report_model.pkl')
    encoder = joblib.load('medical_report_encoder.pkl')
    
    # Define the exact feature columns the model was trained on
    model_columns = ['Age', 'Sex', 'BloodPressure', 'Cholesterol', 'MaxHeartRate', 'Glucose', 
                     'BMI', 'Albumin', 'Bilirubin', 'Alamine_ALT', 'Copper', 'Stage', 
                     'SpecificGravity', 'Hemoglobin']
    
    print("Model and encoder loaded successfully.")
except FileNotFoundError as e:
    print(f"Error loading model/encoder files: {e}. Make sure the .pkl files are in the same folder.")
    model = None
    encoder = None

# --- Define Routes ---

@app.route('/')
def home():
    # This will render the new frontend for medical reports
    return render_template('index_medical.html')

@app.route('/predict', methods=['POST'])
def predict():
    if model is None or encoder is None:
        return jsonify({'error': 'Model not loaded, check server logs.'}), 500

    try:
        # Get the JSON data sent from the browser
        data = request.get_json(force=True)
        
        # Create a dictionary from the input data, ensuring all keys are lowercase
        # for easy matching with the form IDs.
        data_lower = {k.lower(): v for k, v in data.items()}

        # Prepare a list of values for the DataFrame in the correct order
        input_values = []
        for col in model_columns:
            # For 'Sex', we handle the text-to-number conversion
            if col == 'Sex':
                sex_value = 1 if data_lower.get('sex') == 'Male' else 0
                input_values.append(sex_value)
            else:
                # Get the value from the form data, or None if it's missing/empty
                value = data_lower.get(col.lower())
                # Convert to float, or keep as None if it's empty
                input_values.append(float(value) if value is not None else np.nan)

        # Create a DataFrame with one row
        df = pd.DataFrame([input_values], columns=model_columns)
        
        # IMPORTANT: Impute any missing values from the form with the mean
        # This is a simplified approach for the project.
        for col in df.columns:
            if pd.api.types.is_numeric_dtype(df[col]):
                # Fill any NaN values with the column's mean (a simple imputation)
                df[col].fillna(df[col].mean(), inplace=True)
        
        # Make the prediction
        prediction_encoded = model.predict(df)
        
        # Decode the prediction back to the disease name
        predicted_disease = encoder.inverse_transform(prediction_encoded)
        
        # Send the result back to the browser
        return jsonify({'predicted_disease': predicted_disease[0]})

    except Exception as e:
        print(f"Error during prediction: {e}")
        return jsonify({'error': str(e)}), 400

# --- Run the App ---
if __name__ == '__main__':
    app.run(debug=True)