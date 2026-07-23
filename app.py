import streamlit as st
import pandas as pd
import numpy as np
import pickle

st.set_page_config(page_title="Bengaluru House Price Predictor", layout="centered", page_icon="🏡")

# Load model and columns
@st.cache_resource
def load_assets():
    try:
        with open("house_model.pkl", "rb") as f:
            model = pickle.load(f)
        with open("columns.pkl", "rb") as f:
            columns = pickle.load(f)
        return model, columns
    except FileNotFoundError as e:
        st.error(f"Missing file: {e}. Make sure 'house_model.pkl' and 'columns.pkl' are in the same folder as app.py.")
        st.stop()

model, columns = load_assets()

# Extract list of encoded locations from saved feature columns
locations = [col.replace("location_", "") for col in columns if col.startswith("location_")]
locations.sort()

# Streamlit UI
st.title("🏡 Bengaluru House Price Predictor")
st.write("Enter property details to estimate market value in Lakhs.")
st.write("---")

# User Input Controls
selected_location = st.selectbox("Select Location", locations)
total_sqft = st.number_input("Total Area (Square Feet)", min_value=300, max_value=10000, value=1200, step=50)
bhk = st.slider("Number of Bedrooms (BHK)", min_value=1, max_value=6, value=2)
bath = st.slider("Number of Bathrooms", min_value=1, max_value=6, value=2)

if st.button("Predict Price", type="primary"):
    # 1. Create a 1D input array initialized with 0s for all feature columns
    input_vector = np.zeros(len(columns))
    
    try:
        # 2. Fill in continuous numerical features
        input_vector[columns.index('total_sqft')] = total_sqft
        input_vector[columns.index('bath')] = bath
        input_vector[columns.index('bhk')] = bhk
        
        # 3. Set matching location binary indicator to 1 (if present in encoded columns)
        loc_column = f"location_{selected_location}"
        if loc_column in columns:
            input_vector[columns.index(loc_column)] = 1
            
        # 4. Predict using the loaded Scikit-Learn model
        # Passing 2D shape [input_vector] as expected by Scikit-Learn
        predicted_price = model.predict([input_vector])[0]
        
        # Format display (handling negative predictions if model strays)
        if predicted_price < 0:
            st.warning("The input combination resulted in an unrealistic estimate. Please adjust values.")
        else:
            st.success(f"### Estimated Price: ₹{predicted_price:.2f} Lakhs")
            
    except Exception as e:
        st.error(f"Error calculating prediction: {e}")