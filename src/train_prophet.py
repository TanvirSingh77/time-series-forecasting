import pandas as pd
import holidays
from prophet import Prophet


def build_prophet_holidays(df):
    years = sorted(df["ds"].dt.year.unique().tolist())
    india_holidays = holidays.India(years=years)
    holidays_df = pd.DataFrame(
        {
            "ds": list(india_holidays.keys()),
            "holiday": list(india_holidays.values()),
        }
    )
    holidays_df["ds"] = pd.to_datetime(holidays_df["ds"])
    return holidays_df


def train_prophet(df, holidays_df=None):
    model = Prophet(weekly_seasonality=True, yearly_seasonality=True, daily_seasonality=False)
    if holidays_df is not None and not holidays_df.empty:
        model.holidays = holidays_df
    model.fit(df)
    return model


def forecast_prophet(model, periods):
    future = model.make_future_dataframe(periods=periods, freq="D")
    forecast = model.predict(future)
    return forecast[["ds", "yhat"]].tail(periods).reset_index(drop=True)
