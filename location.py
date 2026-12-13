"""Optional, explicit neighbourhood search. Do not log or interpolate queries."""

import logging
import re

import streamlit as st
from geopy.exc import GeopyError
from geopy.extra.rate_limiter import RateLimiter
from geopy.geocoders import Nominatim


def clean_query(text: str) -> str:
    text = " ".join(text.split())
    if not 3 <= len(text) <= 80 or not re.fullmatch(r"[\w .,'()-]+", text):
        raise ValueError("Use 3–80 characters with a neighbourhood and city.")
    return text


@st.cache_resource
def locator() -> RateLimiter:
    client = Nominatim(
        user_agent="trend-aware-house-price/1.0 (github.com/raghu-3113/Trend-Aware-House-Price-Prediction)",
        timeout=6,
    )
    return RateLimiter(
        client.geocode, min_delay_seconds=1.1, max_retries=0, swallow_exceptions=False
    )


@st.cache_data(ttl=86400, max_entries=128, show_spinner=False)
def lookup(query: str) -> tuple[float, float] | None:
    result = locator()(query)
    return (result.latitude, result.longitude) if result else None


def show_map(area: int, rooms: int, price: float) -> None:
    st.subheader("Explore a neighbourhood")
    st.write("The map is for context only. Searching does not change your estimate.")
    st.caption(
        "Use a public area, never a home address. Search sends the place name to OpenStreetMap Nominatim and caches results for 24 hours. Your browser loads Esri imagery and map assets from third parties."
    )
    with st.form("geocode"):
        query = st.text_input(
            "Neighbourhood and city",
            "Madhapur, Hyderabad",
            max_chars=80,
            key="neighbourhood",
            persist_state="page",
        )
        search = st.form_submit_button("Show satellite map", type="primary")
    if search:
        st.session_state.pop("point", None)
        try:
            name = clean_query(query)
            with st.spinner("Finding neighbourhood…"):
                point = lookup(name)
            if point is None:
                st.warning("No match found. Try including the city.")
            else:
                st.session_state.point = point
        except ValueError:
            st.warning(
                "Enter a public neighbourhood and city using 3–80 letters, numbers or basic punctuation."
            )
        except (GeopyError, OSError):
            logging.getLogger(__name__).warning("Neighbourhood search unavailable")
            st.warning("Search is unavailable right now. The valuation still works offline.")
    if "point" in st.session_state:
        import folium
        from streamlit_folium import st_folium

        point = st.session_state.point
        view = folium.Map(
            location=point,
            zoom_start=15,
            tiles="https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
            attr="Esri World Imagery | Geocoding © OpenStreetMap contributors",
        )
        folium.CircleMarker(
            point,
            radius=10,
            color="#ffffff",
            weight=3,
            fill=True,
            fill_color="#0b7463",
            fill_opacity=1,
            popup=f"{area:,} sq ft · {rooms} BHK · ₹{price:,.0f}",
        ).add_to(view)
        st_folium(view, height=400, use_container_width=True, returned_objects=[])
        st.caption(
            "Last search · © [OpenStreetMap contributors](https://www.openstreetmap.org/copyright) · Imagery by Esri"
        )
