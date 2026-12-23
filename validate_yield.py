import json
import os
import pandas as pd
import numpy as np

print("KISANMITRA - TIME-BASED MODEL VALIDATION")
print("----------------------------------------")

# Load dataset
df = pd.read_csv("data/yield_df.csv")
df = df.drop(columns=["Unnamed: 0"], errors="ignore")

features = [
    "Area",
    "Item",
    "Year",
    "average_rain_fall_mm_per_year",
    "pesticides_tonnes",
    "avg_temp"
]

target = "hg/ha_yield"

# Split by year
train_df = df[df["Year"] <= 2010].copy()
test_df = df[df["Year"] > 2010].copy()

print("Training records:", len(train_df))
print("Testing records:", len(test_df))

# Separate features and target
X_train_df = train_df[features].copy()
X_test_df = test_df[features].copy()

y_train = train_df[target].to_numpy(dtype=float)
y_test = test_df[target].to_numpy(dtype=float)

# One-hot encode categorical columns
X_train_df = pd.get_dummies(
    X_train_df,
    columns=["Area", "Item"],
    dtype=float
)

X_test_df = pd.get_dummies(
    X_test_df,
    columns=["Area", "Item"],
    dtype=float
)

# Match test columns with training columns
X_test_df = X_test_df.reindex(
    columns=X_train_df.columns,
    fill_value=0
)

X_train = X_train_df.to_numpy(dtype=float)
X_test = X_test_df.to_numpy(dtype=float)

# Standardize using training data only
mean = X_train.mean(axis=0)
std = X_train.std(axis=0)
std[std == 0] = 1

X_train = (X_train - mean) / std
X_test = (X_test - mean) / std

# Add intercept
X_train = np.column_stack((np.ones(len(X_train)), X_train))
X_test = np.column_stack((np.ones(len(X_test)), X_test))

# Train model
print("\nTraining model...")
weights = np.linalg.lstsq(X_train, y_train, rcond=None)[0]

# Predict later years
predictions = X_test @ weights

# Evaluation
mae = np.mean(np.abs(y_test - predictions))
rmse = np.sqrt(np.mean((y_test - predictions) ** 2))

ss_res = np.sum((y_test - predictions) ** 2)
ss_tot = np.sum((y_test - np.mean(y_test)) ** 2)
r2 = 1 - (ss_res / ss_tot)

print("\nTIME-BASED VALIDATION RESULTS")
print("--------------------------------")
print("MAE:", round(mae, 2))
print("RMSE:", round(rmse, 2))
print("R2 Score:", round(r2, 4))

print("\nValidation completed!")

# Save validation results
os.makedirs("outputs", exist_ok=True)

validation_results = {
    "training_period": "1990-2010",
    "testing_period": "2011-2013",
    "training_records": int(len(train_df)),
    "testing_records": int(len(test_df)),
    "MAE": float(mae),
    "RMSE": float(rmse),
    "R2": float(r2)
}

with open("outputs/yield_validation_metrics.json", "w") as f:
    json.dump(validation_results, f, indent=4)

print("Validation results saved successfully!")
