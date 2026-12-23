
import pandas as pd
import numpy as np
import pickle

print("KisanMitra - Crop Yield Prediction")
print("----------------------------------")

# Load the trained model
with open("models/yield_model.pkl", "rb") as f:
    model = pickle.load(f)

weights = model["weights"]
mean = model["mean"]
std = model["std"]
feature_columns = model["feature_columns"]

# Get valid country and crop names
areas = [
    col[5:] for col in feature_columns
    if col.startswith("Area_")
]

crops = [
    col[5:] for col in feature_columns
    if col.startswith("Item_")
]

# Take input from the user
area = input("\nEnter country/region: ").strip()
crop = input("Enter crop name: ").strip()

year = float(input("Enter year: "))
rainfall = float(input("Enter average annual rainfall (mm): "))
pesticides = float(input("Enter pesticide usage (tonnes): "))
temperature = float(input("Enter average temperature (°C): "))

# Match names without case sensitivity
area_match = {x.lower(): x for x in areas}
crop_match = {x.lower(): x for x in crops}

if area.lower() not in area_match:
    print("\nInvalid country/region.")
    print("Available examples:", ", ".join(areas[:10]))
    raise SystemExit

if crop.lower() not in crop_match:
    print("\nInvalid crop.")
    print("Available crops:", ", ".join(crops))
    raise SystemExit

area = area_match[area.lower()]
crop = crop_match[crop.lower()]

# Prepare input in the same format used during training
input_data = pd.DataFrame([{
    "Area": area,
    "Item": crop,
    "Year": year,
    "average_rain_fall_mm_per_year": rainfall,
    "pesticides_tonnes": pesticides,
    "avg_temp": temperature
}])

input_data = pd.get_dummies(
    input_data,
    columns=["Area", "Item"],
    dtype=float
)

input_data = input_data.reindex(
    columns=feature_columns,
    fill_value=0
)

# Convert to NumPy and add intercept
X = input_data.to_numpy(dtype=float)
X = (X - mean) / std
X = np.column_stack((np.ones(len(X)), X))

# Predict yield
predicted_yield = X @ weights

print("\n----------------------------------")
print("CROP YIELD PREDICTION")
print("----------------------------------")
print("Country/Region:", area)
print("Crop:", crop)
print("Year:", int(year))
print("Estimated Yield:", round(float(predicted_yield[0]), 2), "hg/ha")
print("----------------------------------")
