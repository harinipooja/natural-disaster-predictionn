import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import pickle
import os

def visualize_results():
    # Load the dataset
    data_path = 'data/disaster_data.csv'
    if not os.path.exists(data_path):
        print(f"Data file {data_path} not found.")
        return
    
    df = pd.read_csv(data_path)
    
    # Load the model
    model_path = 'models/disaster_model.pkl'
    if not os.path.exists(model_path):
        print(f"Model file {model_path} not found.")
        return
        
    with open(model_path, 'rb') as f:
        model = pickle.load(f)
        
    # Create output directory for plots
    if not os.path.exists('plots'):
        os.makedirs('plots')
        
    # Plot 1: Feature Distribution by Disaster Class
    plt.figure(figsize=(15, 5))
    
    plt.subplot(1, 3, 1)
    sns.boxplot(x='disaster', y='rainfall', data=df)
    plt.title('Rainfall vs Disaster')
    
    plt.subplot(1, 3, 2)
    sns.boxplot(x='disaster', y='temperature', data=df)
    plt.title('Temperature vs Disaster')
    
    plt.subplot(1, 3, 3)
    sns.boxplot(x='disaster', y='seismic_activity', data=df)
    plt.title('Seismic Activity vs Disaster')
    
    plt.tight_layout()
    plt.savefig('plots/feature_distributions.png')
    print("Saved feature distributions plot to plots/feature_distributions.png")
    
    # Plot 2: Feature Importance
    plt.figure(figsize=(8, 6))
    features = ['rainfall', 'temperature', 'seismic_activity']
    importances = model.feature_importances_
    sns.barplot(x=importances, y=features)
    plt.title('Feature Importance for Disaster Prediction')
    plt.xlabel('Importance')
    plt.savefig('plots/feature_importance.png')
    print("Saved feature importance plot to plots/feature_importance.png")
    
    plt.show()

if __name__ == "__main__":
    visualize_results()
