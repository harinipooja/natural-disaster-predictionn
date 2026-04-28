import pickle
import pandas as pd
import os

def predict_disaster(rainfall, temperature, seismic_activity):
    model_path = 'models/disaster_model.pkl'
    if not os.path.exists(model_path):
        print(f"Model file {model_path} not found. Please train the model first.")
        return
    
    with open(model_path, 'rb') as f:
        model = pickle.load(f)
        
    input_data = pd.DataFrame([[rainfall, temperature, seismic_activity]], 
                              columns=['rainfall', 'temperature', 'seismic_activity'])
    
    prediction = model.predict(input_data)[0]
    probability = model.predict_proba(input_data)[0][1]
    
    return prediction, probability

if __name__ == "__main__":
    print("Disaster Prediction Tool")
    try:
        rainfall = float(input("Enter rainfall (mm): "))
        temperature = float(input("Enter temperature (C): "))
        seismic_activity = float(input("Enter seismic activity (Richter): "))
        
        prediction, probability = predict_disaster(rainfall, temperature, seismic_activity)
        
        if prediction == 1:
            print(f"\nWarning: High Disaster Risk Detected!")
            print(f"Risk Probability: {probability:.2%}")
        else:
            print(f"\nStatus: Low Disaster Risk.")
            print(f"Risk Probability: {probability:.2%}")
            
    except ValueError:
        print("Please enter valid numerical values.")
