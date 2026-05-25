import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt

# -----------------------------
# LOAD MODEL & SCALER
# -----------------------------

model = joblib.load("model.pkl")
scaler = joblib.load("scaler.pkl")

# -----------------------------
# PAGE TITLE
# -----------------------------

st.set_page_config(page_title="House Price Prediction")

st.title("🏠 House Price Prediction")

# -----------------------------
# LOAD DATASET
# -----------------------------

df = pd.read_csv("Housing.csv")

st.subheader("Dataset Preview")
st.dataframe(df.head())

# -----------------------------
# USER INPUTS
# -----------------------------

st.subheader("Enter House Details")

area = st.slider("Area", 500, 10000, 3000)
bedrooms = st.slider("Bedrooms", 1, 10, 3)
bathrooms = st.slider("Bathrooms", 1, 10, 2)
stories = st.slider("Stories", 1, 5, 2)
parking = st.slider("Parking", 0, 5, 1)

# -----------------------------
# PREDICTION
# -----------------------------

if st.button("Predict Price"):

    input_data = np.array([
        [area, bedrooms, bathrooms, stories, parking]
    ])

    scaled_data = scaler.transform(input_data)

    prediction = model.predict(scaled_data)

    st.success(f"Predicted Price: ₹ {prediction[0]:,.0f}")



# --------------------------------
# ACTUAL VS PREDICTED GRAPH
# --------------------------------

from sklearn.model_selection import train_test_split

# Features
X = df[[
    "area",
    "bedrooms",
    "bathrooms",
    "stories",
    "parking"
]]

# Target
y = df["price"]

# Split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Scale test data
X_test_scaled = scaler.transform(X_test)

# Predictions
y_pred = model.predict(X_test_scaled)

# --------------------------------
# GRAPH
# --------------------------------

st.subheader("📈 Actual vs Predicted Prices")

fig, ax = plt.subplots(figsize=(8,6))

ax.scatter(y_test, y_pred)

# Perfect prediction line
ax.plot(
    [y_test.min(), y_test.max()],
    [y_test.min(), y_test.max()],
    'r--'
)

ax.set_xlabel("Actual Prices")
ax.set_ylabel("Predicted Prices")
ax.set_title("Actual vs Predicted")

st.pyplot(fig)
