import streamlit as st
import joblib
import numpy as np
import pandas as pd
import shap
import matplotlib.pyplot as plt
import folium
from streamlit_folium import st_folium
from geopy.geocoders import Nominatim
from geopy.exc import GeocoderUnavailable, GeocoderTimedOut

# --------------------------------------------------
# Page config
# --------------------------------------------------
st.set_page_config(page_title="Real Estate AI Platform", layout="wide")

# --------------------------------------------------
# Load resources
# --------------------------------------------------
model = joblib.load("models/model.pkl")
data = pd.read_csv("data/housing.csv")
data["house_age"] = 2025 - data["year_built"]

FEATURES = [
    "area", "bedrooms", "bathrooms", "house_age",
    "location_score", "amenities_count",
    "distance_city_center", "demand_index"
]

# --------------------------------------------------
# Geocoder
# --------------------------------------------------
geolocator = Nominatim(user_agent="real_estate_ai_app")

def get_lat_lon(location_name):
    try:
        location = geolocator.geocode(location_name, timeout=10)
        if location:
            return location.latitude, location.longitude
        return None, None
    except (GeocoderUnavailable, GeocoderTimedOut):
        return None, None

# --------------------------------------------------
# Sidebar – Inputs
# --------------------------------------------------
st.sidebar.header("🏠 Property Details")

location_name = st.sidebar.text_input(
    "Enter Property Location",
    "Madhapur, Hyderabad"
)

area = st.sidebar.number_input("Area (sq.ft)", 800, 4000, 1500)
bedrooms = st.sidebar.number_input("Bedrooms (BHK)", 1, 5, 2)
bathrooms = st.sidebar.number_input("Bathrooms", 1, 5, 2)
house_age = st.sidebar.number_input("House Age (years)", 0, 50, 10)

location_score = st.sidebar.slider("Location Score", 1, 10, 7)
amenities_count = st.sidebar.slider("Amenities Count", 0, 10, 5)
distance_city_center = st.sidebar.slider("Distance from City Center (km)", 1, 30, 10)
demand_index = st.sidebar.slider("Demand Index", 0.5, 1.0, 0.75, 0.01)
trend_factor = st.sidebar.slider("Market Trend Factor", 0.9, 1.2, 1.05, 0.01)

input_df = pd.DataFrame([[
    area, bedrooms, bathrooms, house_age,
    location_score, amenities_count,
    distance_city_center, demand_index
]], columns=FEATURES)

base_price = model.predict(input_df)[0]
final_price = base_price * trend_factor

# --------------------------------------------------
# Tabs
# --------------------------------------------------
tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
    "💰 Price Prediction",
    "🔍 Explainable AI",
    "📐 Area Comparison",
    "📊 Cost & ROI",
    "🛰️ Satellite Map",
    "📈 Time Forecast"
])

# --------------------------------------------------
# TAB 1 – PRICE
# --------------------------------------------------
with tab1:
    st.header("💰 Price Prediction")
    st.success(f"Base Price: ₹ {round(base_price,2)}")
    st.info(f"Trend Adjusted Price: ₹ {round(final_price,2)}")

    mean_price = data["price"].mean()
    std_price = data["price"].std()

    if final_price > mean_price + 1.5 * std_price:
        st.error("⚠️ Overpriced Property")
    elif final_price < mean_price - 1.5 * std_price:
        st.warning("⬇️ Underpriced Opportunity")
    else:
        st.success("✅ Fairly Priced")

# --------------------------------------------------
# TAB 2 – SHAP
# --------------------------------------------------
with tab2:
    st.header("🔍 Explainable AI (SHAP)")
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(input_df)

    fig, ax = plt.subplots(figsize=(8, 4))
    shap.summary_plot(shap_values, input_df, plot_type="bar", show=False)
    st.pyplot(fig)

# --------------------------------------------------
# TAB 3 – AREA COMPARISON
# --------------------------------------------------
with tab3:
    st.header("📐 Same BHK – Different Area")

    area_a = st.number_input("Area A (sq.ft)", 800, 4000, 1500)
    area_b = st.number_input("Area B (sq.ft)", 800, 4000, 2000)

    df_a = input_df.copy()
    df_b = input_df.copy()
    df_a["area"] = area_a
    df_b["area"] = area_b

    price_a = model.predict(df_a)[0] * trend_factor
    price_b = model.predict(df_b)[0] * trend_factor

    fig, ax = plt.subplots()
    ax.bar([str(area_a), str(area_b)], [price_a, price_b])
    ax.set_ylabel("Price (₹)")
    st.pyplot(fig)

# --------------------------------------------------
# TAB 4 – COST & ROI
# --------------------------------------------------
with tab4:
    st.header("📊 Cost per Sq.ft")

    areas = np.arange(800, 3000, 100)
    cpsf = []

    for a in areas:
        temp = input_df.copy()
        temp["area"] = a
        p = model.predict(temp)[0] * trend_factor
        cpsf.append(p / a)

    fig, ax = plt.subplots()
    ax.plot(areas, cpsf)
    ax.set_xlabel("Area (sq.ft)")
    ax.set_ylabel("₹ / sq.ft")
    st.pyplot(fig)

# --------------------------------------------------
# TAB 5 – SATELLITE MAP (UPDATED)
# --------------------------------------------------
with tab5:
    st.header("🛰️ Satellite View – Property Location")

    lat, lon = get_lat_lon(location_name)

    if lat and lon:
        m = folium.Map(
            location=[lat, lon],
            zoom_start=17,
            tiles="https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
            attr="Esri World Imagery"
        )

        folium.Marker(
            location=[lat, lon],
            popup=f"""
            <b>{location_name}</b><br>
            Area: {area} sq.ft<br>
            BHK: {bedrooms}<br>
            Price: ₹ {round(final_price,2)}
            """,
            icon=folium.Icon(color="blue", icon="home")
        ).add_to(m)

        st_folium(m, width=750, height=450)
    else:
        st.error("❌ Location not found. Please enter a valid location.")

# --------------------------------------------------
# TAB 6 – TIME SERIES
# --------------------------------------------------
with tab6:
    st.header("📈 Price Forecast")

    years = np.arange(2016, 2026)
    hist_prices = np.linspace(
        data["price"].mean() * 0.8,
        data["price"].mean() * 1.2,
        len(years)
    )

    future_years = np.arange(2026, 2031)
    coef = np.polyfit(years, hist_prices, 1)
    future_prices = coef[0] * future_years + coef[1]

    fig, ax = plt.subplots()
    ax.plot(years, hist_prices, label="Historical")
    ax.plot(future_years, future_prices, linestyle="--", label="Forecast")
    ax.legend()
    st.pyplot(fig)
