import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score
import pickle
import os

def train_model():
    # Load the dataset
    data_path = 'data/disaster_data.csv'
    if not os.path.exists(data_path):
        print(f"Data file {data_path} not found.")
        return
    
    df = pd.read_csv(data_path)
    
    # Define features and target
    X = df[['rainfall', 'temperature', 'seismic_activity']]
    y = df['disaster']
    
    # Split the data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Initialize and train the model
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    
    # Evaluate the model
    y_pred = model.predict(X_test)
    print("Model Evaluation:")
    print(f"Accuracy: {accuracy_score(y_test, y_pred):.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))
    
    # Save the model
    if not os.path.exists('models'):
        os.makedirs('models')
        
    with open('models/disaster_model.pkl', 'wb') as f:
        pickle.dump(model, f)
    print("\nModel saved to models/disaster_model.pkl")

if __name__ == "__main__":
    train_model()
