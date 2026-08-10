# Used Car Price Prediction using Machine Learning

![Car Icon](https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.0.0/svgs/solid/car.svg)

A realistic supervised machine learning regression project that estimates used-car prices in PKR.

## Dataset
1,800 synthetic but realistic used-car listings representing the Pakistani market.

## Features
Brand, model, year, mileage, engine size, fuel type, transmission, condition, city and previous owners.

## Model
Random Forest Regressor with preprocessing for missing values and categorical variables.

## Current test performance
- MAE: PKR 122,138
- RMSE: PKR 254,151
- R²: 0.9511

## Workflow
Dataset → EDA → preprocessing → train/test split → Random Forest → evaluation → prediction → visualization

## Commands
```bash
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
python src/eda.py
python src/train_model.py
python src/predict.py
python src/visualize_predictions.py
```

## Prediction visualizations
- `actual_vs_predicted_price.png`
- `prediction_error_distribution.png`
- `prediction_results.csv`

The diagonal line in the actual-vs-predicted chart represents perfect predictions. Points closer to it are more accurate.

## Structure
```text
used-car-price-prediction/
├── data/used_cars.csv
├── models/car_price_model.pkl
├── models/metrics.json
├── models/sample_prediction.txt
├── notebooks/EDA.md
├── notebooks/figures/
├── src/eda.py
├── src/train_model.py
├── src/predict.py
├── src/visualize_predictions.py
├── requirements.txt
├── .gitignore
└── README.md
```
## Author

**HIBA FATIMA**
