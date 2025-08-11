# California House Price Estimator - Streamlit App

import streamlit as st
from sklearn.datasets import fetch_california_housing
from sklearn.linear_model import LinearRegression
import numpy as np

st.title("🏡 California House Price Estimator")
st.markdown("Estimate housing prices based on features using a trained Linear Regression model.")

# Load and train model
@st.cache_data
def load_model():
    data = fetch_california_housing()
    X = data.data
    y = data.target
    model = LinearRegression()
    model.fit(X, y)
    return model, data.feature_names

model, feature_names = load_model()

# Feature sliders
st.sidebar.header("Set House Features")
MedInc = st.sidebar.slider("Median Income (10k USD)", 0.5, 15.0, 3.0)
HouseAge = st.sidebar.slider("House Age", 1, 50, 20)
AveRooms = st.sidebar.slider("Avg Rooms per House", 1.0, 10.0, 5.0)
AveBedrms = st.sidebar.slider("Avg Bedrooms per House", 0.5, 5.0, 1.0)
Population = st.sidebar.slider("Block Population", 100.0, 5000.0, 1000.0)
AveOccup = st.sidebar.slider("Avg Occupants per House", 1.0, 10.0, 3.0)
Latitude = st.sidebar.slider("Latitude", 32.0, 42.0, 37.0)
Longitude = st.sidebar.slider("Longitude", -124.0, -114.0, -118.0)

# Predict
input_features = np.array([[MedInc, HouseAge, AveRooms, AveBedrms, Population, AveOccup, Latitude, Longitude]])
prediction = model.predict(input_features)[0] * 100000

st.subheader("📈 Predicted House Price")
st.success(f"${prediction:,.2f}")
