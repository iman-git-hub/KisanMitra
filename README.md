
# KisanMitra – Crop Yield Prediction
## Member 1: Machine Learning – Regression

### 1. Project Overview
The Crop Yield Prediction module estimates agricultural crop yield using historical agricultural data and Multiple Linear Regression.

### 2. Dataset
Dataset: Crop Yield Prediction Dataset (Kaggle)

File: data/yield_df.csv

Historical data period: 1990–2013

### 3. Input Features
- Country/Region (Area)
- Crop Name (Item)
- Year
- Average Annual Rainfall (mm)
- Pesticide Usage (tonnes)
- Average Temperature (°C)

### 4. Machine Learning Algorithm
Multiple Linear Regression implemented using NumPy.

Pandas is used for data processing and categorical encoding.

### 5. Model Performance

Random Train-Test Split:
- MAE: 29,945.86
- RMSE: 43,441.29
- R² Score: 0.7436

Time-Based Validation:
- Training Period: 1990–2010
- Testing Period: 2011–2013
- MAE: 33,737.14
- RMSE: 50,601.44
- R² Score: 0.7238

### 6. Important Files

- train_yield.py – Trains the regression model.
- predict_yield.py – Interactive prediction program.
- yield_predictor.py – Reusable prediction function.
- validate_yield.py – Time-based model validation.
- test_yield_predictor.py – Tests the prediction function.
- models/yield_model.pkl – Saved trained model.
- models/yield_metrics.json – Random-split evaluation results.
- outputs/yield_validation_metrics.json – Time-based validation results.

### 7. Backend Integration

Import the prediction function:

from yield_predictor import predict_yield

Example:

result = predict_yield(
    area="India",
    crop="Rice, paddy",
    year=2026,
    rainfall=1083,
    pesticides=5000,
    temperature=25
)

The function returns:

{
    "country": "India",
    "crop": "Rice, paddy",
    "year": 2026,
    "estimated_yield_hg_ha": 71699.44
}

### 8. Limitations
- Dataset contains historical records only up to 2013.
- Predictions depend on the quality and range of training data.
- The 2026 prediction is an extrapolation, not a verified farm-level forecast.
- Results should be treated as estimates.

### 9. Team Responsibility
Member 1: Crop Yield Prediction using Machine Learning Regression.
