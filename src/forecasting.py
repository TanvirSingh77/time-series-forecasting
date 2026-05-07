import pandas as pd
import numpy as np
import holidays
from datetime import timedelta
from .feature_engineering import get_feature_columns


def _create_date_features(row_date):
    return {
        "day_of_week": row_date.dayofweek,
        "month": row_date.month,
    }


def _create_holiday_flag(row_date, india_holidays):
    return int(row_date in india_holidays)


def forecast_with_xgb(model, history_df, horizon, india_holidays):
    output = []
    recent_values = history_df["sales"].tolist()
    last_date = history_df["date"].max()

    for day_index in range(1, horizon + 1):
        future_date = last_date + timedelta(days=day_index)
        row = _create_date_features(future_date)
        row["holiday_flag"] = _create_holiday_flag(future_date, india_holidays)

        for lag in [1, 7, 30]:
            row[f"lag_{lag}"] = recent_values[-lag] if len(recent_values) >= lag else np.nan

        row["rolling_mean_7"] = np.mean(recent_values[-7:]) if len(recent_values) >= 7 else np.nan
        row["rolling_std_7"] = np.std(recent_values[-7:], ddof=0) if len(recent_values) >= 7 else np.nan

        feature_df = pd.DataFrame([row])[get_feature_columns()]
        feature_df = feature_df.ffill().bfill().fillna(0)
        prediction = float(model.predict(feature_df)[0])
        output.append(prediction)
        recent_values.append(prediction)

    return output


def forecast_with_lstm(model, scaler, history_df, horizon=56, window_size=30):
    from numpy import array

    recent_values = history_df["sales"].values.reshape(-1, 1)
    scaled = scaler.transform(recent_values)
    sequence = list(scaled[-window_size:].flatten())
    predictions = []

    for _ in range(horizon):
        x_input = np.array(sequence[-window_size:]).reshape(1, window_size, 1)
        yhat = float(model.predict(x_input, verbose=0)[0, 0])
        predictions.append(yhat)
        sequence.append(yhat)

    predictions = scaler.inverse_transform(np.array(predictions).reshape(-1, 1)).flatten()
    return predictions


def generate_forecast_results(cleaned_df, model_store, best_models_by_state, horizon=56):
    import holidays
    india_holidays = holidays.India(years=range(cleaned_df["date"].dt.year.min(), cleaned_df["date"].dt.year.max() + 2))
    forecast_rows = []
    for state, model_name in best_models_by_state.items():
        history = cleaned_df[cleaned_df["state"] == state].copy().sort_values("date")
        if model_name == "ARIMA":
            model = model_store["ARIMA"][state]
            preds = model.get_forecast(steps=horizon).predicted_mean.values
        elif model_name == "PROPHET":
            model = model_store["PROPHET"][state]
            forecast = model.make_future_dataframe(periods=horizon, freq="D")
            forecast = model.predict(forecast)
            preds = forecast["yhat"].tail(horizon).values
        elif model_name == "XGBoost":
            model = model_store["XGBoost"][state]
            preds = forecast_with_xgb(model, history, horizon, india_holidays)
        elif model_name == "LSTM":
            model, scaler = model_store["LSTM"][state]
            preds = forecast_with_lstm(model, scaler, history, horizon=horizon)
        else:
            continue

        last_date = history["date"].max()
        for idx, value in enumerate(preds, start=1):
            forecast_rows.append(
                {
                    "state": state,
                    "date": (last_date + timedelta(days=idx)).date().isoformat(),
                    "predicted_sales": float(value),
                    "model_used": model_name,
                }
            )

    return pd.DataFrame(forecast_rows)


def plot_forecast_summary(cleaned_df, forecast_df, metrics_df, output_path):
    import matplotlib.pyplot as plt
    import matplotlib
    matplotlib.use('Agg')  # Use non-interactive backend to avoid Tk dependency

    states = cleaned_df["state"].unique().tolist()
    selected_state = states[0] if states else None
    recent_history = cleaned_df[cleaned_df["state"] == selected_state].tail(120) if selected_state else pd.DataFrame()
    state_forecast = forecast_df[forecast_df["state"] == selected_state] if selected_state else pd.DataFrame()

    fig, axes = plt.subplots(3, 1, figsize=(12, 18))

    if not recent_history.empty:
        axes[0].plot(recent_history["date"], recent_history["sales"], label="Actual", color="black")
        axes[0].set_title(f"Recent Actual Sales for {selected_state}")
        axes[0].legend()

    if not state_forecast.empty:
        axes[1].plot(pd.to_datetime(state_forecast["date"]), state_forecast["predicted_sales"], label="Forecast", color="tab:green")
        axes[1].set_title(f"Future 56-Day Forecast for {selected_state}")
        axes[1].legend()

    metrics_pivot = metrics_df.pivot_table(index="model", values="rmse")
    metrics_pivot.plot(kind="bar", legend=False, ax=axes[2], color="tab:blue")
    axes[2].set_title("Model RMSE Comparison")
    axes[2].set_ylabel("RMSE")

    plt.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)
