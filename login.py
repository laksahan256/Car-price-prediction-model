import streamlit as st
import pandas as pd
import pickle
import numpy as np
import sqlite3
import hashlib
from sklearn.preprocessing import LabelEncoder

# Database functions
def create_users_table():
    conn = sqlite3.connect("users.db")
    c = conn.cursor()
    c.execute('''CREATE TABLE IF NOT EXISTS users (id INTEGER PRIMARY KEY, username TEXT UNIQUE, password TEXT)''')
    conn.commit()
    conn.close()

def hash_password(password):
    return hashlib.sha256(password.encode()).hexdigest()

def register_user(username, password):
    conn = sqlite3.connect("users.db")
    c = conn.cursor()
    try:
        c.execute("INSERT INTO users (username, password) VALUES (?, ?)", (username, hash_password(password)))
        conn.commit()
    except sqlite3.IntegrityError:
        return False
    finally:
        conn.close()
    return True

def validate_user(username, password):
    conn = sqlite3.connect("users.db")
    c = conn.cursor()
    c.execute("SELECT * FROM users WHERE username = ? AND password = ?", (username, hash_password(password)))
    user = c.fetchone()
    conn.close()
    return user

# Initialize database
create_users_table()

# Authentication system
st.sidebar.title("User Authentication")
if "logged_in" not in st.session_state:
    st.session_state.logged_in = False
    st.session_state.username = ""

if not st.session_state.logged_in:
    choice = st.sidebar.radio("Select", ["Login", "Register"])
    
    if choice == "Register":
        username = st.sidebar.text_input("Username")
        password = st.sidebar.text_input("Password", type="password")
        if st.sidebar.button("Register"):
            if register_user(username, password):
                st.sidebar.success("Registration successful! Please log in.")
            else:
                st.sidebar.error("Username already exists!")
    
    elif choice == "Login":
        username = st.sidebar.text_input("Username")
        password = st.sidebar.text_input("Password", type="password")
        if st.sidebar.button("Login"):
            if validate_user(username, password):
                st.session_state.logged_in = True
                st.session_state.username = username
                st.rerun()
            else:
                st.sidebar.error("Invalid credentials!")
else:
    st.sidebar.write(f"Logged in as: {st.session_state.username}")
    if st.sidebar.button("Logout"):
        st.session_state.logged_in = False
        st.session_state.username = ""
        st.rerun()

# If logged in, show the main app
if st.session_state.logged_in:
    st.title("Car Price Prediction App")
    st.subheader("Predict the price of your car based on its features")
    
    @st.cache_resource
    def load_model():
        with open('random_forest_model.pkl', 'rb') as file:
            model = pickle.load(file)
        return model
    
    @st.cache_data
    def load_data():
        car_data = pd.read_csv('Cardetails.csv')
        car_data.dropna(inplace=True)
        encoders = {}
        for column in ['Brand', 'Body', 'Engine Type', 'Registration', 'Model']:
            le = LabelEncoder()
            le.fit(car_data[column])
            encoders[column] = le
        min_max = {feature: (car_data[feature].min(), car_data[feature].max()) for feature in ['Mileage', 'EngineV', 'Year', 'Engine Capacity', 'Cylinder Amount']}
        return encoders, min_max, car_data
    
    model = load_model()
    encoders, min_max, car_data = load_data()
    
    st.sidebar.header("Car Features")
    brand = st.sidebar.selectbox("Brand", sorted(car_data['Brand'].unique()))
    body = st.sidebar.selectbox("Body Type", sorted(car_data['Body'].unique()))
    engine_type = st.sidebar.selectbox("Engine Type", sorted(car_data['Engine Type'].unique()))
    registration = st.sidebar.selectbox("Registration", sorted(car_data['Registration'].unique()))
    model_name = st.sidebar.selectbox("Model", sorted(car_data[car_data['Brand'] == brand]['Model'].unique()))
    
    mileage = st.sidebar.slider("Mileage (thousands km)", int(min_max['Mileage'][0]), int(min_max['Mileage'][1]), 100)
    engine_v = st.sidebar.slider("Engine Volume (liters)", float(min_max['EngineV'][0]), 6.5, 2.0, step=0.1)
    year = st.sidebar.slider("Year", int(min_max['Year'][0]), 2020, 2010)
    engine_capacity = st.sidebar.slider("Engine Capacity", int(min_max['Engine Capacity'][0]), int(min_max['Engine Capacity'][1]), int(min_max['Engine Capacity'][0]))
    cylinder_amount = st.sidebar.slider("Cylinder Amount", int(min_max['Cylinder Amount'][0]), int(min_max['Cylinder Amount'][1]), int(min_max['Cylinder Amount'][0]))
    
    def predict_price():
        input_data = pd.DataFrame({
            'Mileage': [mileage], 'EngineV': [engine_v], 'Engine Capacity': [engine_capacity],
            'Year': [year], 'Cylinder Amount': [cylinder_amount],
            'brand_enc': [encoders['Brand'].transform([brand])[0]],
            'body_enc': [encoders['Body'].transform([body])[0]],
            'engine_type_enc': [encoders['Engine Type'].transform([engine_type])[0]],
            'regis_enc': [encoders['Registration'].transform([registration])[0]],
            'model_enc': [encoders['Model'].transform([model_name])[0]]
        })
        return model.predict(input_data)[0]
    
    if st.sidebar.button("Predict Price"):
        price = predict_price()
        st.success(f"### Estimated Car Price: LKR {price*296:,.2f}")
