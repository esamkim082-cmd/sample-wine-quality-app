import pickle
import streamlit as st
import numpy as np

# Load the saved model and scaler
model = pickle.load(open('model.pkl', 'rb'))
scaler = pickle.load(open('scaler.pkl', 'rb'))

st.title("🍷 Tanzania Wine Quality Predictor")
st.write("Determine the quality of Dodoma wines using AI.")

# User Inputs
wine_type = st.selectbox("Wine Color", ("Red", "White"))
type_val = 1 if wine_type == "Red" else 0

alcohol = st.slider("Alcohol Content (%)", 8.0, 15.0, 10.0)
volatile_acidity = st.number_input("Volatile Acidity", value=0.5)
sulphates = st.number_input("Sulphates", value=0.6)
# Simplified inputs for other features to keep the app clean
fixed_acidity = st.number_input("Fixed Acidity", value=7.0)
citric_acid = st.number_input("Citric Acid", value=0.3)
residual_sugar = st.number_input("Residual Sugar", value=2.0)
chlorides = st.number_input("Chlorides", value=0.08)
free_so2 = st.number_input("Free Sulfur Dioxide", value=15.0)
total_so2 = st.number_input("Total Sulfur Dioxide", value=45.0)
density = st.number_input("Density", value=0.99)
ph = st.number_input("pH Level", value=3.3)

if st.button("Predict Quality"):
    # Arrange features in the exact same order as training data
    features = np.array([[fixed_acidity, volatile_acidity, citric_acid, residual_sugar, 
                          chlorides, free_so2, total_so2, density, ph, sulphates, 
                          alcohol, type_val]])
    
    # Scale inputs before prediction
    scaled_features = scaler.transform(features)
    prediction = model.predict(scaled_features)
    
    st.success(f"Predicted Quality Score: {prediction[0]:.2f}")
    if prediction[0] >= 6.5:
        st.write("This wine is of **Export Grade** quality.")
    else:
        st.write("This wine is of **Local Market** quality.")