import pandas as pd
import numpy as np
import os

def generate_synthetic_data(num_samples=1000):
    np.random.seed(42)
    
    # Generate random features
    rainfall = np.random.uniform(0, 500, num_samples)  # mm
    temperature = np.random.uniform(-10, 50, num_samples)  # Celsius
    seismic_activity = np.random.uniform(0, 9, num_samples)  # Richter scale
    
    # Generate target based on some logic (e.g., high rainfall + seismic activity -> potential disaster)
    # Disaster = 1 if (rainfall > 300 and seismic_activity > 4) or (seismic_activity > 7) or (rainfall > 450)
    disaster_risk = (rainfall * 0.4 + seismic_activity * 50 + temperature * 2) / 100
    # Add some noise
    disaster_risk += np.random.normal(0, 1, num_samples)
    
    # Threshold for disaster (1 = yes, 0 = no)
    disaster = (disaster_risk > 3.5).astype(int)
    
    data = pd.DataFrame({
        'rainfall': rainfall,
        'temperature': temperature,
        'seismic_activity': seismic_activity,
        'disaster': disaster
    })
    
    # Save to CSV
    if not os.path.exists('data'):
        os.makedirs('data')
        
    data.to_csv('data/disaster_data.csv', index=False)
    print(f"Generated {num_samples} samples and saved to data/disaster_data.csv")

if __name__ == "__main__":
    generate_synthetic_data()
