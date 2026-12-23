
import pandas as pd
import numpy as np
import json
import os
import pickle

print("Loading Crop Yield Dataset...")

# 1. Load dataset
df = pd.read_csv("data/yield_df.csv")
df = df.drop(columns=["Unnamed: 0"], errors="ignore")

# 2. Select features and target
features = [
    "Area",
    "Item",
    "Year",
    "average_rain_fall_mm_per_year",
    "pesticides_tonnes",
    "avg_temp"
]

target = "hg/ha_yield"

X = df[features].copy()
y = df[target].to_numpy(dtype=float)

# 3. Convert categorical columns into numerical columns
X = pd.get_dummies(
    X,
    columns=["Area", "Item"],
    dtype=float
)

# 4. Convert to NumPy
X = X.to_numpy(dtype=float)

# 5. Add bias column
X = np.column_stack((np.ones(len(X)), X))

# 6. Split data into training and testing
np.random.seed(42)

indices = np.random.permutation(len(X))
split = int(0.8 * len(X))

train_idx = indices[:split]
test_idx = indices[split:]

X_train = X[train_idx]
X_test = X[test_idx]

y_train = y[train_idx]
y_test = y[test_idx]

print("Training records:", len(X_train))
print("Testing records:", len(X_test))

# 7. Standardize features (excluding bias column)
mean = X_train[:, 1:].mean(axis=0)
std = X_train[:, 1:].std(axis=0)
std[std == 0] = 1

X_train[:, 1:] = (X_train[:, 1:] - mean) / std
X_test[:, 1:] = (X_test[:, 1:] - mean) / std

# 8. Train Linear Regression using least squares
print("\nTraining Linear Regression...")

weights = np.linalg.lstsq(
    X_train,
    y_train,
    rcond=None
)[0]

# 9. Predict
predictions = X_test @ weights

# 10. Evaluate model
mae = np.mean(np.abs(y_test - predictions))
rmse = np.sqrt(np.mean((y_test - predictions) ** 2))

ss_res = np.sum((y_test - predictions) ** 2)
ss_tot = np.sum((y_test - np.mean(y_test)) ** 2)

r2 = 1 - (ss_res / ss_tot)

print("\nMODEL RESULTS")
print("----------------------------")
print("MAE:", round(mae, 2))
print("RMSE:", round(rmse, 2))
print("R2 Score:", round(r2, 4))

# 11. Save model information
os.makedirs("models", exist_ok=True)
os.makedirs("outputs", exist_ok=True)

model_data = {
    "weights": weights,
    "mean": mean,
    "std": std,
    "feature_columns": list(
        pd.get_dummies(
            pd.read_csv("data/yield_df.csv")
            .drop(columns=["Unnamed: 0"], errors="ignore")[features],
            columns=["Area", "Item"],
            dtype=float
        ).columns
    )
}

with open("models/yield_model.pkl", "wb") as f:
    pickle.dump(model_data, f)

# 12. Save metrics
metrics = {
    "model": "NumPy Multiple Linear Regression",
    "MAE": float(mae),
    "RMSE": float(rmse),
    "R2": float(r2)
}

with open("models/yield_metrics.json", "w") as f:
    json.dump(metrics, f, indent=4)

# 13. Save predictions
pd.DataFrame({
    "Actual Yield": y_test,
    "Predicted Yield": predictions
}).to_csv("outputs/yield_predictions.csv", index=False)

print("\nTRAINING COMPLETED!")
print("Model saved: models/yield_model.pkl")
print("Metrics saved: models/yield_metrics.json")
print("Predictions saved: outputs/yield_predictions.csv")
