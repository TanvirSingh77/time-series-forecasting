# Forecasting System

A production-ready end-to-end time series forecasting system built with Python. This solution handles daily sales forecasting for multiple states using the provided real sales dataset, compares four forecasting models, generates automated forecasts, and exposes predictions through a FastAPI backend.

## Assignment Alignment

This project is aligned to the assignment requirements:
- Trains and evaluates ARIMA/SARIMA, Prophet, XGBoost, and LSTM models
- Creates lag, rolling statistic, date, and holiday features
- Uses time-series train/validation splits with no random sampling
- Handles missing dates and values strictly using the dataset in `data/sales_data.xlsx`
- Uses actual dataset values only; no synthetic data is generated or used
- Exposes forecasts via a REST API powered by FastAPI

## Features

- Daily sales forecasting for each state using real dataset
- Supports ARIMA/SARIMA, Prophet, XGBoost, and LSTM
- Automatically compares model performance and selects the best model
- Handles missing dates, missing values, outliers, and seasonality
- Includes feature engineering with lag, rolling, date, and holiday features
- Generates CSV outputs, model metrics, and forecast plots
- Provides a REST API for health checks, state forecasts, model metrics, and available states

## Dataset

The system uses real sales data from `data/sales_data.xlsx` with columns:
- State: State name
- Date: Date of sales
- Total: Sales amount (target variable)
- Category: Product category

Data is preprocessed to handle missing dates, missing values, duplicates, and outliers. The pipeline strictly uses this dataset and does not generate or incorporate synthetic data.

## Forecasting Objective

Forecast next 8 weeks (56 days) of sales for each state independently using the best performing model.

## Models Used

1. **SARIMA**: Statistical model handling trends and seasonality
2. **Prophet**: Facebook's forecasting library with yearly/weekly seasonality and holidays
3. **XGBoost**: Tree-based regressor using engineered features
4. **LSTM**: Neural network for sequence prediction

## Feature Engineering

Implemented exactly as requested:

**Lag Features:**
- lag_1: 1-day lag
- lag_7: 7-day lag
- lag_30: 30-day lag

**Rolling Features:**
- rolling_mean_7: 7-day rolling mean
- rolling_std_7: 7-day rolling standard deviation

**Date Features:**
- day_of_week: Day of week (0-6)
- month: Month of year (1-12)

**Holiday Feature:**
- holiday_flag: Binary flag for Indian holidays using holidays package

Features are generated separately for each state to prevent data leakage.

## Time-Series Split

Strict time-series validation to avoid leakage:
- Training: All historical data except latest 56 days
- Validation: Latest 56 days
- No random splits or sklearn train_test_split used

## Folder Structure

```text
forecasting-system/
├── data/
│   └── sales_data.xlsx          # Real sales dataset
├── notebooks/
│   └── EDA.ipynb                # Exploratory analysis
├── models/                      # Trained model artifacts
│   ├── arima_model.pkl
│   ├── prophet_model.pkl
│   ├── xgb_model.pkl
│   ├── lstm_model.h5
│   └── best_model.txt
├── outputs/                     # Generated results
│   ├── forecast_results.csv     # 56-day forecasts
│   ├── model_metrics.csv        # Performance metrics
│   └── forecast_plot.png        # Visualization
├── src/                         # Modular source code
├── api/
│   └── app.py                   # FastAPI backend
├── main.py                      # Pipeline orchestrator
├── requirements.txt             # Dependencies
├── README.md                    # Documentation
└── .gitignore
```

## Installation

1. Clone or open the repository in VS Code.
2. Create a Python environment:

```bash
python -m venv .venv
```

3. Activate the environment:

```bash
# Windows PowerShell
.\.venv\Scripts\Activate.ps1

# Windows CMD
.\.venv\Scripts\activate.bat
```

4. Install dependencies:

```bash
pip install -r requirements.txt
```

## How to Run the Project

Run the end-to-end pipeline from the repository root:

```bash
python main.py
```

This will:
- Load `data/sales_data.xlsx`
- Preprocess the dataset (handle missing values, duplicates, outliers)
- Create features (lags, rolling stats, dates, holidays)
- Train ARIMA, Prophet, XGBoost, and LSTM models per state
- Evaluate each model and save metrics
- Generate 56-day forecasts for each state
- Save model artifacts and outputs

## How to Run the API

Start the FastAPI server from the repository root:

```bash
uvicorn api.app:app --reload
```

Then open Swagger UI:

```text
http://127.0.0.1:8000/docs
```

## API Endpoints

- `GET /health` — API health check
- `GET /predict/{state}` — Forecast for a given state
- `GET /best-model` — Best global model name
- `GET /metrics` — Metrics for all models and states
- `GET /states` — Available state list

## Results

The pipeline saves:

- `outputs/forecast_results.csv`: 56-day forecasts per state
- `outputs/model_metrics.csv`: RMSE, MAE, MAPE for each model/state
- `outputs/forecast_plot.png`: Visualization plots
- `models/best_model.txt`: Best performing model

## Future Improvements

- Add cross-validation for time-series folds
- Support additional forecasting horizons
- Add model explainability dashboards
- Add parallel training for faster execution
- Extend API to serve live retraining and batch forecasts
