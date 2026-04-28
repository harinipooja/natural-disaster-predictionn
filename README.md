# Disaster Guard: Natural Disaster Prediction System

Disaster Guard is a machine learning-based web application designed to predict the risk of natural disasters by analyzing environmental data such as rainfall, temperature, and seismic activity. The system aims to provide early warnings to improve disaster preparedness.

## 🚀 Features

- **Machine Learning Engine**: Uses a Random Forest Classifier trained on historical environmental patterns.
- **Interactive Web Interface**: A modern, responsive website built with Flask and Bootstrap.
- **Real-time Risk Analysis**: Input current environmental data to get immediate risk probability and alerts.
- **Data Visualization**: Includes tools to visualize feature importance and data distributions.

## 🛠️ Tech Stack

- **Backend**: Python, Flask
- **Machine Learning**: Scikit-learn, Pandas, NumPy
- **Frontend**: HTML5, CSS3 (Bootstrap 5), FontAwesome
- **Visualization**: Matplotlib, Seaborn
- **Alternative UI**: Streamlit

## 📂 Project Structure

- `web_app.py`: Main Flask application server.
- `app.py`: Alternative Streamlit application.
- `model_trainer.py`: Script to train the ML model.
- `data_generator.py`: Script to generate synthetic environmental data.
- `predict.py`: CLI tool for quick predictions.
- `visualizer.py`: Script to generate analysis plots.
- `templates/`: HTML templates for the web app.
- `models/`: Contains the saved `disaster_model.pkl`.
- `data/`: Contains the `disaster_data.csv` dataset.
- `plots/`: Generated visualization images.

## ⚙️ Installation & Setup

1. **Install Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

2. **Generate Data & Train Model** (if not already done):
   ```bash
   python data_generator.py
   python model_trainer.py
   ```

3. **Run the Website**:
   ```bash
   python web_app.py
   ```

## 📊 How it Works

The model analyzes three key parameters:
1. **Rainfall (mm)**: High rainfall levels are correlated with flood risks.
2. **Temperature (°C)**: Extreme temperatures can indicate various environmental stresses.
3. **Seismic Activity (Richter)**: Higher values on the Richter scale indicate increased earthquake risk.

The system calculates a probability score and classifies the risk as either **High** or **Low**.
