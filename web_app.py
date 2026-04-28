from flask import Flask, render_template, request, jsonify
import pickle
import pandas as pd
import os
import numpy as np

app = Flask(__name__)

# Load the model
MODEL_PATH = 'models/disaster_model.pkl'

def load_model():
    if os.path.exists(MODEL_PATH):
        with open(MODEL_PATH, 'rb') as f:
            return pickle.load(f)
    return None

model = load_model()

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if model is None:
        return jsonify({'error': 'Model not trained yet.'}), 500
    
    try:
        data = request.form
        rainfall = float(data['rainfall'])
        temperature = float(data['temperature'])
        seismic_activity = float(data['seismic_activity'])
        
        input_df = pd.DataFrame([[rainfall, temperature, seismic_activity]], 
                                columns=['rainfall', 'temperature', 'seismic_activity'])
        
        prediction = int(model.predict(input_df)[0])
        probability = float(model.predict_proba(input_df)[0][1])
        
        result = {
            'prediction': prediction,
            'probability': f"{probability:.2%}",
            'risk_level': 'High' if prediction == 1 else 'Low',
            'alert_class': 'danger' if prediction == 1 else 'success'
        }
        
        return render_template('index.html', result=result, inputs=data)
    
    except Exception as e:
        return render_template('index.html', error=str(e))

if __name__ == '__main__':
    app.run(debug=True, port=5000)
