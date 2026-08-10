# Used Car Price Prediction - EDA

## Goal
Predict the price of a used car from realistic vehicle and listing information.

## ML task
This is supervised **regression** because `price_pkr` is a continuous numerical target.

## Features
Brand, model, year, mileage, engine size, fuel type, transmission, condition, city and previous owners.

## Model
Random Forest Regressor.

## Evaluation
- MAE: average absolute price error
- RMSE: emphasizes larger errors
- R²: explained variance

## Prediction visualizations
- Actual vs predicted price
- Prediction error distribution
