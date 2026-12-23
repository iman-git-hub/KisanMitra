
import pandas as pd
import numpy as np
import pickle
import re

# Load trained crop yield model
with open("models/yield_model.pkl", "rb") as f:
    model = pickle.load(f)

weights = model["weights"]
mean = model["mean"]
std = model["std"]
feature_columns = model["feature_columns"]


# Get available countries and crops
areas = [
    col[5:] for col in feature_columns
    if col.startswith("Area_")
]

crops = [
    col[5:] for col in feature_columns
    if col.startswith("Item_")
]


# Normalize names to handle spaces and capitalization
def normalize_name(value):
    value = re.sub(r"\s*,\s*", ", ", value.strip())
    return " ".join(value.split()).casefold()


# Crop yield prediction function
def predict_yield(area, crop, year, rainfall, pesticides, temperature):

    area_lookup = {normalize_name(x): x for x in areas}
    crop_lookup = {normalize_name(x): x for x in crops}

    area_key = normalize_name(area)
    crop_key = normalize_name(crop)

    if area_key not in area_lookup:
        raise ValueError("Country/region not found in dataset.")

    if crop_key not in crop_lookup:
        raise ValueError("Crop not found in dataset.")

    area = area_lookup[area_key]
    crop = crop_lookup[crop_key]

    # Prepare input data
    input_data = pd.DataFrame([{
        "Area": area,
        "Item": crop,
        "Year": year,
        "average_rain_fall_mm_per_year": rainfall,
        "pesticides_tonnes": pesticides,
        "avg_temp": temperature
    }])

    # Convert categorical values into dummy columns
    input_data = pd.get_dummies(
        input_data,
        columns=["Area", "Item"],
        dtype=float
    )

    # Match training feature order
    input_data = input_data.reindex(
        columns=feature_columns,
        fill_value=0
    )

    # Apply the same scaling used during training
    X = input_data.to_numpy(dtype=float)
    X = (X - mean) / std

    # Add intercept column
    X = np.column_stack((np.ones(len(X)), X))

    # Generate prediction
    prediction = float((X @ weights)[0])

    return {
        "country": area,
        "crop": crop,
        "year": year,
        "estimated_yield_hg_ha": round(prediction, 2)
    }
