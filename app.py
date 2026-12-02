# ==========================================
# AIRBNB PRICE PREDICTION - STREAMLIT APP
# ==========================================

import streamlit as st
import pandas as pd
import joblib


# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Airbnb Price Prediction",
    page_icon="🏠",
    layout="wide"
)


# ==========================================
# 2. CUSTOM TITLE
# ==========================================

st.title("🏠 Airbnb Price Prediction System")

st.write(
    "Predict Airbnb rental prices in New York City "
    "using Machine Learning."
)

st.divider()


# ==========================================
# 3. LOAD SAVED MODEL
# ==========================================

@st.cache_resource
def load_model():

    model_bundle = joblib.load("best_model.pkl")

    model = model_bundle["model"]

    features = model_bundle["features"]

    model_name = model_bundle["model_name"]

    return model, features, model_name


# ==========================================
# 4. LOAD DATASET
# ==========================================

@st.cache_data
def load_dataset():

    df = pd.read_csv("AB_NYC_2019.csv")

    df.drop_duplicates(inplace=True)

    df = df[df["price"] > 0]

    return df


# ==========================================
# 5. LOAD MODEL AND DATA
# ==========================================

try:

    model, features, model_name = load_model()

    df = load_dataset()

    st.success("Machine Learning Model Loaded Successfully!")

except Exception as e:

    st.error(f"Error loading model or dataset: {e}")

    st.stop()


# ==========================================
# 6. MODEL INFORMATION
# ==========================================

st.subheader("🤖 Model Information")

col1, col2 = st.columns(2)

col1.metric(
    "Selected ML Model",
    model_name
)

col2.metric(
    "Total Properties",
    f"{len(df):,}"
)

st.divider()


# ==========================================
# 7. USER INPUT SECTION
# ==========================================

st.subheader("🏡 Enter Property Details")

col1, col2 = st.columns(2)


with col1:

    neighbourhood_group = st.selectbox(
        "Neighbourhood Group",
        sorted(df["neighbourhood_group"].dropna().unique())
    )

    neighbourhood = st.selectbox(
        "Neighbourhood",
        sorted(df["neighbourhood"].dropna().unique())
    )

    room_type = st.selectbox(
        "Room Type",
        sorted(df["room_type"].dropna().unique())
    )

    latitude = st.number_input(
        "Latitude",
        min_value=40.0,
        max_value=41.0,
        value=40.75
    )

    longitude = st.number_input(
        "Longitude",
        min_value=-74.3,
        max_value=-73.6,
        value=-73.98
    )


with col2:

    minimum_nights = st.number_input(
        "Minimum Nights",
        min_value=1,
        max_value=365,
        value=2
    )

    number_of_reviews = st.number_input(
        "Number of Reviews",
        min_value=0,
        value=10
    )

    reviews_per_month = st.number_input(
        "Reviews Per Month",
        min_value=0.0,
        value=1.0
    )

    calculated_host_listings_count = st.number_input(
        "Host Listings Count",
        min_value=1,
        value=1
    )

    availability_365 = st.slider(
        "Availability Per Year",
        min_value=0,
        max_value=365,
        value=180
    )


# ==========================================
# 8. PRICE PREDICTION
# ==========================================

st.divider()

if st.button(
    "🔮 Predict Airbnb Price",
    use_container_width=True
):

    input_data = pd.DataFrame([{

        "neighbourhood_group": neighbourhood_group,

        "neighbourhood": neighbourhood,

        "room_type": room_type,

        "latitude": latitude,

        "longitude": longitude,

        "minimum_nights": minimum_nights,

        "number_of_reviews": number_of_reviews,

        "reviews_per_month": reviews_per_month,

        "calculated_host_listings_count":
            calculated_host_listings_count,

        "availability_365": availability_365

    }])

    try:

        # Arrange input columns in training order
        input_data = input_data[features]

        # Predict price
        prediction = model.predict(input_data)[0]

        st.success("Price Prediction Completed Successfully!")

        st.subheader("💰 Predicted Airbnb Price")

        st.metric(
            label="Estimated Price Per Night",
            value=f"${prediction:,.2f}"
        )

        st.balloons()

    except Exception as e:

        st.error(f"Prediction Error: {e}")


# ==========================================
# 9. FOOTER
# ==========================================

st.divider()

st.caption(
    "Airbnb NYC 2019 | Machine Learning Project "
    "| Price Prediction System"
)