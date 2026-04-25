import streamlit as st
import pickle
import numpy as np
import pandas as pd


with open("weather_model.pkl", "rb") as file:
    data = pickle.load(file)

model = data["model"]      
columns = data["columns"]
st.title("🌡️ Temperature Predictor - Maharashtra")
st.markdown("Predict average temperature for a city by month and year.")

st.subheader("Input Details")

col1, col2, col3 = st.columns(3)

with col1:
    prcp = st.number_input("Precipitation (mm)", min_value=0.0, value=5.0)

with col2:
    pres = st.number_input("Pressure (hPa)", min_value=900.0, max_value=1050.0, value=1010.0)

with col3:
    month = st.selectbox("Month", list(range(1, 13)),
                         format_func=lambda x: ['Jan','Feb','Mar','Apr','May','Jun',
                                                  'Jul','Aug','Sep','Oct','Nov','Dec'][x-1])

col4, col5 = st.columns(2)

with col4:
    year = st.number_input("Year", min_value=2000, max_value=2030, value=2024)

with col5:
    cities = ['Ahmednagar','Akola','Amravati','Aurangabad','Badlapur','Barshi',
              'Beed','Bhiwandi','Bhusawal','Chandrapur','Dhule','Ichalkaranji',
              'Jalgaon','Kolhapur','Latur','Malegaon','Mumbai','Nagpur','Nanded',
              'Nandurbar','Nashik','Navi Mumbai','Osmanabad','Panvel','Parbhani',
              'Pimpri Chinchwad','Pune','Sangli','Satara','Solapur','Thane',
              'Ulhasnagar','Vasai Virar','Wardha','Yavatmal']
    city = st.selectbox("City", cities)

if st.button("Predict Temperature"):
    # Build one-hot encoded city columns
    city_cols = [f'city_{c}' for c in cities]
    city_data = {col: 0 for col in city_cols}
    city_data[f'city_{city}'] = 1

    input_dict = {'prcp': prcp, 'pres': pres, 'month': month,
                  'year': year, **city_data}

    input_df = pd.DataFrame([input_dict])
    prediction = model.predict(input_df)[0]

    st.success(f"### Predicted Avg Temperature: {prediction:.1f} °C")

    col1, col2, col3 = st.columns(3)
    col1.metric("City", city)
    col2.metric("Month", ['Jan','Feb','Mar','Apr','May','Jun',
                           'Jul','Aug','Sep','Oct','Nov','Dec'][month-1])
    col3.metric("Year", year)

    # Chart - temperature across all months for selected city
    st.markdown("---")
    st.subheader(f"📊 Monthly Temperature Trend — {city}")

    monthly_temps = []
    for m in range(1, 13):
        city_data2 = {col: 0 for col in city_cols}
        city_data2[f'city_{city}'] = 1
        row = {'prcp': prcp, 'pres': pres, 'month': m,
               'year': year, **city_data2}
        temp = model.predict(pd.DataFrame([row]))[0]
        monthly_temps.append(round(temp, 1))

    chart_df = pd.DataFrame({
        'Avg Temp (°C)': monthly_temps
    }, index=['Jan','Feb','Mar','Apr','May','Jun',
              'Jul','Aug','Sep','Oct','Nov','Dec'])

    st.line_chart(chart_df)