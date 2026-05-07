import logging
from pathlib import Path
import pandas as pd

from src.utils import setup_logging, save_dataframe, save_pickle
from src.preprocessing import load_sales_data, clean_sales_data, get_state_list
from src.feature_engineering import prepare_features, get_feature_columns
from src.train_arima import tune_sarima, forecast_sarima
from src.train_prophet import build_prophet_holidays, train_prophet, forecast_prophet
from src.train_xgb import train_xgb_model
from src.train_lstm import train_lstm, forecast_lstm
from src.evaluate import calculate_metrics, compile_metrics, select_best_model
from src.forecasting import generate_forecast_results, plot_forecast_summary


def run_pipeline():
    logger = setup_logging()
    base_dir = Path(__file__).resolve().parent
    data_path = base_dir / "data" / "sales_data.xlsx"
    models_dir = base_dir / "models"
    outputs_dir = base_dir / "outputs"
    models_dir.mkdir(parents=True, exist_ok=True)
    outputs_dir.mkdir(parents=True, exist_ok=True)

    logger.info("Starting forecasting pipeline")
    sales_df = load_sales_data(data_path, logger=logger)
    cleaned_df = clean_sales_data(sales_df, logger=logger)
    feature_df = prepare_features(cleaned_df)
    feature_columns = get_feature_columns()
    states = get_state_list(cleaned_df)

    metrics = []
    model_store = {"ARIMA": {}, "PROPHET": {}, "XGBoost": {}, "LSTM": {}}

    for state in states:
        state_data = feature_df[feature_df["state"] == state].copy()
        if state_data.empty:
            logger.warning("Skipping state %s because there is no feature data", state)
            continue

        # Time-series split: all except latest 56 days for training, latest 56 for validation
        val_start = state_data["date"].max() - pd.Timedelta(days=55)
        train_features = state_data[state_data["date"] < val_start].copy()
        val_features = state_data[state_data["date"] >= val_start].copy()

        state_series = cleaned_df[cleaned_df["state"] == state].set_index("date")["sales"].sort_index()
        train_series = state_series[state_series.index < val_start].copy()
        val_series = state_series[state_series.index >= val_start].copy()

        if len(train_series) < 90 or len(val_series) < 10:
            logger.warning("State %s does not have enough data to train models reliably", state)
            continue

        logger.info("Training models for state %s", state)

        # SARIMA
        try:
            arima_model = tune_sarima(train_series, seasonal_period=7)
            arima_pred = forecast_sarima(arima_model, len(val_series))
            model_store["ARIMA"][state] = arima_model
            arima_metrics = calculate_metrics(val_series.values, arima_pred)
            metrics.append({"state": state, "model": "ARIMA", **arima_metrics})
            logger.info("ARIMA complete for %s", state)
        except Exception as exc:
            logger.error("ARIMA failed for state %s: %s", state, exc)

        # Prophet
        try:
            prophet_train = train_features[["date", "sales"]].rename(columns={"date": "ds", "sales": "y"})
            holidays_df = build_prophet_holidays(prophet_train)
            prophet_model = train_prophet(prophet_train, holidays_df)
            prophet_pred = forecast_prophet(prophet_model, len(val_series))["yhat"].values
            model_store["PROPHET"][state] = prophet_model
            prophet_metrics = calculate_metrics(val_series.values, prophet_pred)
            metrics.append({"state": state, "model": "PROPHET", **prophet_metrics})
            logger.info("Prophet complete for %s", state)
        except Exception as exc:
            logger.error("Prophet failed for state %s: %s", state, exc)

        # XGBoost
        try:
            train_X = train_features[feature_columns]
            train_y = train_features["sales"]
            val_X = val_features[feature_columns]
            val_y = val_features["sales"]
            xgb_model = train_xgb_model(train_X, train_y, val_X, val_y)
            xgb_pred = xgb_model.predict(val_X)
            model_store["XGBoost"][state] = xgb_model
            xgb_metrics = calculate_metrics(val_y.values, xgb_pred)
            metrics.append({"state": state, "model": "XGBoost", **xgb_metrics})
            logger.info("XGBoost complete for %s", state)
        except Exception as exc:
            logger.error("XGBoost failed for state %s: %s", state, exc)

        # LSTM
        try:
            lstm_model, lstm_scaler = train_lstm(train_series, window_size=30, epochs=15, batch_size=16)
            lstm_pred = forecast_lstm(lstm_model, lstm_scaler, train_series, horizon=len(val_series), window_size=30)
            model_store["LSTM"][state] = (lstm_model, lstm_scaler)
            lstm_metrics = calculate_metrics(val_series.values, lstm_pred)
            metrics.append({"state": state, "model": "LSTM", **lstm_metrics})
            logger.info("LSTM complete for %s", state)
        except Exception as exc:
            logger.error("LSTM failed for state %s: %s", state, exc)

    metrics_df = compile_metrics(metrics)
    if metrics_df.empty:
        raise RuntimeError("No model metrics were generated. Pipeline cannot continue.")

    save_dataframe(metrics_df, outputs_dir / "model_metrics.csv")
    logger.info("Saved model metrics to %s", outputs_dir / "model_metrics.csv")

    global_best_model, grouped_metrics = select_best_model(metrics_df)
    with open(models_dir / "best_model.txt", "w", encoding="utf-8") as file:
        file.write(global_best_model)
    logger.info("Selected best global model: %s", global_best_model)

    best_by_state = (
        metrics_df.loc[metrics_df.groupby("state")["rmse"].idxmin()][["state", "model"]].set_index("state")["model"].to_dict()
    )

    forecast_df = generate_forecast_results(cleaned_df, model_store, best_by_state, horizon=56)
    save_dataframe(forecast_df, outputs_dir / "forecast_results.csv")
    logger.info("Saved forecast results to %s", outputs_dir / "forecast_results.csv")

    plot_forecast_summary(cleaned_df, forecast_df, metrics_df, outputs_dir / "forecast_plot.png")
    logger.info("Saved forecast summary plot to %s", outputs_dir / "forecast_plot.png")

    save_pickle(model_store["ARIMA"], models_dir / "arima_model.pkl")
    save_pickle(model_store["PROPHET"], models_dir / "prophet_model.pkl")
    save_pickle(model_store["XGBoost"], models_dir / "xgb_model.pkl")
    if model_store["LSTM"]:
        last_state = next(reversed(model_store["LSTM"]))
        lstm_model, lstm_scaler = model_store["LSTM"][last_state]
        lstm_model.save(models_dir / "lstm_model.h5")
        save_pickle(lstm_scaler, models_dir / "lstm_scaler.pkl")
    logger.info("Saved model artifacts to %s", models_dir)
    logger.info("Forecasting pipeline finished successfully")


if __name__ == "__main__":
    run_pipeline()
