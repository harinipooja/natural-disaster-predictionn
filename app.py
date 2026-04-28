import streamlit as st
import pandas as pd
import numpy as np
import pickle
import os
import matplotlib.pyplot as plt
import seaborn as sns

# Page configuration
st.set_page_config(
    page_title="Disaster Prediction System",
    page_icon="🌍",
    layout="wide"
)

# Load the model
@st.cache_resource
def load_model():
    model_path = 'models/disaster_model.pkl'
    if os.path.exists(model_path):
        with open(model_path, 'rb') as f:
            return pickle.load(f)
    return None

# Load the data
@st.cache_data
def load_data():
    data_path = 'data/disaster_data.csv'
    if os.path.exists(data_path):
        return pd.read_csv(data_path)
    return None

def main():
    st.title("🌍 Natural Disaster Prediction System")
    st.markdown("""
    This application uses machine learning to predict the risk of natural disasters based on environmental factors.
    Enter the values below to get a risk assessment.
    """)

    model = load_model()
    df = load_data()

    if model is None:
        st.error("Model file not found. Please run the training script first.")
        return

    # Sidebar for inputs
    st.sidebar.header("Input Environmental Parameters")
    
    rainfall = st.sidebar.slider("Rainfall (mm)", 0.0, 500.0, 250.0)
    temperature = st.sidebar.slider("Temperature (°C)", -10.0, 50.0, 25.0)
    seismic_activity = st.sidebar.slider("Seismic Activity (Richter)", 0.0, 9.0, 2.0)

    # Main layout with columns
    col1, col2 = st.columns([1, 1])

    with col1:
        st.subheader("Prediction Result")
        
        # Prepare input for prediction
        input_df = pd.DataFrame([[rainfall, temperature, seismic_activity]], 
                                columns=['rainfall', 'temperature', 'seismic_activity'])
        
        prediction = model.predict(input_df)[0]
        probability = model.predict_proba(input_df)[0][1]

        if prediction == 1:
            st.warning("⚠️ High Disaster Risk Detected!")
            st.metric("Risk Level", f"{probability:.2%}", delta="HIGH RISK", delta_color="inverse")
        else:
            st.success("✅ Low Disaster Risk.")
            st.metric("Risk Level", f"{probability:.2%}", delta="LOW RISK", delta_color="normal")
            
        st.info(f"""
        **Parameters Summary:**
        - Rainfall: {rainfall} mm
        - Temperature: {temperature} °C
        - Seismic Activity: {seismic_activity} Richter
        """)

    with col2:
        st.subheader("Analysis & Visualizations")
        if df is not None:
            plot_type = st.selectbox("Choose a visualization", 
                                     ["Feature Distributions", "Feature Importance"])
            
            if plot_type == "Feature Distributions":
                fig, ax = plt.subplots(figsize=(8, 6))
                feature_to_plot = st.selectbox("Select feature to view distribution", 
                                               ['rainfall', 'temperature', 'seismic_activity'])
                sns.boxplot(x='disaster', y=feature_to_plot, data=df, ax=ax)
                ax.set_title(f'{feature_to_plot.capitalize()} vs Disaster')
                st.pyplot(fig)
                
            elif plot_type == "Feature Importance":
                fig, ax = plt.subplots(figsize=(8, 6))
                features = ['rainfall', 'temperature', 'seismic_activity']
                importances = model.feature_importances_
                sns.barplot(x=importances, y=features, ax=ax)
                ax.set_title('Feature Importance for Prediction')
                st.pyplot(fig)

    # Historical Data View
    if st.checkbox("Show Historical Data Sample"):
        st.subheader("Recent Environmental Records")
        st.dataframe(df.tail(10))

if __name__ == "__main__":
    main()
