import streamlit as st
import pandas as pd
import pickle
import numpy as np
from sklearn.preprocessing import LabelEncoder

# Set the page title and add a header
st.set_page_config(page_title="Car Price Predictor", layout="wide")
st.title("Car Price Prediction App")
st.subheader("Predict the price of your car based on its features")

# Load the model and dictionaries
@st.cache_resource
def load_model():
    with open('random_forest_model.pkl', 'rb') as file:
        model = pickle.load(file)
    return model

# Function to load data for encoding references
@st.cache_data
def load_data():
    car_data = pd.read_csv('Cardetails.csv')
    car_data.dropna(axis=0, inplace=True)
    
    # Create dictionaries for encoding
    brand_dic = {}
    body_dic = {}
    engine_type_dic = {}
    registration_dic = {}
    model_dic = {}
    
    # Create encoders
    encoders = {}
    for column, dic in [('Brand', brand_dic), ('Body', body_dic), 
                         ('Engine Type', engine_type_dic), 
                         ('Registration', registration_dic), 
                         ('Model', model_dic)]:
        le = LabelEncoder()
        le.fit(car_data[column])
        encoders[column] = le
        for num, lbl in enumerate(le.classes_):
            dic[lbl] = num
    
    # Get min/max values for numerical features
    min_max = {
        'Mileage': (car_data['Mileage'].min(), car_data['Mileage'].max()),
        'EngineV': (car_data['EngineV'].min(), car_data['EngineV'].max()),
        'Year': (car_data['Year'].min(), 2020),
        'Engine Capacity': (car_data['Engine Capacity'].min(), car_data['Engine Capacity'].max()),
        'Cylinder Amount': (car_data['Cylinder Amount'].min(), car_data['Cylinder Amount'].max())
    }
    return encoders, min_max, car_data

try:
    model = load_model()
    encoders, min_max, car_data = load_data()
    
    # Extract unique values for each category
    unique_brands = sorted(car_data['Brand'].unique())
    unique_bodies = sorted(car_data['Body'].unique())
    unique_engine_types = sorted(car_data['Engine Type'].unique())
    unique_registration = sorted(car_data['Registration'].unique())
    
    # Create a sidebar for inputs
    st.sidebar.header("Car Features")
    
    # Create input widgets in the sidebar
    col1, col2 = st.sidebar.columns(2)
    
    with col1:
        brand = st.selectbox("Brand", unique_brands)
        body = st.selectbox("Body Type", unique_bodies)
        engine_type = st.selectbox("Engine Type", unique_engine_types)
        registration = st.selectbox("Registration", unique_registration)
    
    with col2:
        mileage = st.slider("Mileage (thousands km)", 
                          int(min_max['Mileage'][0]/10)*10, 
                          int(min_max['Mileage'][1]/10)*10, 
                          100)
        engine_v = st.slider("Engine Volume (liters)", 
                           float(round(min_max['EngineV'][0], 1)), 
                           6.5, 
                           2.0, 
                           step=0.1)
        year = st.slider("Year", 
                       int(min_max['Year'][0]), 
                       int(min_max['Year'][1]), 
                       2010)
    
    engine_capacity = st.sidebar.slider("Engine Capacity", 
                                        int(min_max['Engine Capacity'][0]),
                                        int(min_max['Engine Capacity'][1]),
                                        int(min_max['Engine Capacity'][0]))
    
    cylinder_amount = st.sidebar.slider("Cylinder Amount", 
                                        int(min_max['Cylinder Amount'][0]),
                                        int(min_max['Cylinder Amount'][1]),
                                        int(min_max['Cylinder Amount'][0]))
    
    # Get available models for the selected brand
    brand_models = car_data[car_data['Brand'] == brand]['Model'].unique()
    model_name = st.sidebar.selectbox("Model", sorted(brand_models))
    
    # Create a function for prediction
    def predict_price():
        # Encode categorical features
        brand_encoded = encoders['Brand'].transform([brand])[0]
        body_encoded = encoders['Body'].transform([body])[0]
        engine_type_encoded = encoders['Engine Type'].transform([engine_type])[0]
        registration_encoded = encoders['Registration'].transform([registration])[0]
        model_encoded = encoders['Model'].transform([model_name])[0]
        
        # Create input data
        input_data = pd.DataFrame({
            'Mileage': [mileage],
            'EngineV': [engine_v],
            'Engine Capacity': [engine_capacity],
            'Year': [year],
            'Cylinder Amount': [cylinder_amount],
            'brand_enc': [brand_encoded],
            'body_enc': [body_encoded],
            'engine_type_enc': [engine_type_encoded],
            'regis_enc': [registration_encoded],
            'model_enc': [model_encoded]
        })
        
        # Make prediction
        prediction = model.predict(input_data)[0]
        
        return prediction
    
    # Button for prediction
    if st.sidebar.button("Predict Price"):
        price = predict_price()
        
        # Display prediction
        st.success(f"### Estimated Car Price: LKR {price*296:,.2f}")
        
    
    st.sidebar.info("This app uses a Random Forest Regression model trained on car data to predict car prices based on various features.")

except Exception as e:
    st.error(f"An error occurred: {e}")
    st.info("Please make sure that the model file 'random_forest_model_2.pkl' and 'final_cardetails.csv' are in the same directory as this app.")
