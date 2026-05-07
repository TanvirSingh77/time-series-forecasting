import logging
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import pandas as pd


class ForecastPoint(BaseModel):
    date: str
    predicted_sales: float


class ForecastResponse(BaseModel):
    state: str
    best_model: str
    forecast: list[ForecastPoint]


class BestModelResponse(BaseModel):
    best_model: str


class MetricsResponse(BaseModel):
    metrics: list


class StatesResponse(BaseModel):
    states: list[str]


logger = logging.getLogger("forecast_api")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
app = FastAPI(
    title="Forecasting System API",
    description="A production-style API for serving time series forecasts by state.",
    version="1.0.0",
)

FORECAST_DF = None
METRICS_DF = None
BEST_MODEL = None
STATES = []


def load_data():
    global FORECAST_DF, METRICS_DF, BEST_MODEL, STATES
    forecast_path = "outputs/forecast_results.csv"
    metrics_path = "outputs/model_metrics.csv"
    best_model_path = "models/best_model.txt"

    try:
        FORECAST_DF = pd.read_csv(forecast_path)
        METRICS_DF = pd.read_csv(metrics_path)
        with open(best_model_path, "r", encoding="utf-8") as file:
            BEST_MODEL = file.read().strip()
        STATES = sorted(FORECAST_DF["state"].unique().tolist())
        logger.info("Loaded data for API with %d states", len(STATES))
    except FileNotFoundError as error:
        logger.error("Failed to load API data: %s", error)
        raise


@app.on_event("startup")
def startup_event():
    load_data()


@app.get("/")
def root():
    return {
        "message": "Forecasting System API",
        "version": "1.0.0",
        "endpoints": {
            "/health": "Health check",
            "/states": "List all available states",
            "/predict/{state}": "Get forecast for a state",
            "/best-model": "Get best performing model",
            "/metrics": "Get model metrics"
        }
    }


@app.get("/health")
def health_check():
    return {"status": "running"}


@app.get("/predict/{state}", response_model=ForecastResponse)
def get_forecast(state: str):
    if FORECAST_DF is None:
        raise HTTPException(status_code=500, detail="Forecast data is not loaded")
    matched = FORECAST_DF[FORECAST_DF["state"].str.lower() == state.strip().lower()]
    if matched.empty:
        raise HTTPException(status_code=404, detail=f"State '{state}' not found")
    state_best_model = matched["model_used"].iloc[0] if "model_used" in matched.columns else BEST_MODEL
    forecast_records = [
        {"date": row["date"], "predicted_sales": float(row["predicted_sales"]) }
        for _, row in matched.sort_values("date").iterrows()
    ]
    return {
        "state": state,
        "best_model": state_best_model,
        "forecast": forecast_records,
    }


@app.get("/best-model", response_model=BestModelResponse)
def get_best_model():
    return {"best_model": BEST_MODEL}


@app.get("/metrics", response_model=MetricsResponse)
def get_metrics():
    return {"metrics": METRICS_DF.to_dict(orient="records")} 


@app.get("/states", response_model=StatesResponse)
def get_states():
    return {"states": STATES}
