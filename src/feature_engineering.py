import pandas as pd
import numpy as np
import holidays
from .utils import setup_logging


def add_date_features(df, date_col="date"):
    df = df.copy()
    df["day_of_week"] = df[date_col].dt.dayofweek
    df["month"] = df[date_col].dt.month
    return df


def add_holiday_feature(df, date_col="date"):
    df = df.copy()
    start_year = df[date_col].dt.year.min()
    end_year = df[date_col].dt.year.max()
    india_holidays = holidays.India(years=list(range(start_year, end_year + 1)))
    df["holiday_flag"] = df[date_col].isin(india_holidays).astype(int)
    return df


def add_lag_rolling_features(df, target_col="sales", group_col="state"):
    df = df.copy()
    df = df.sort_values([group_col, "date"])
    for lag in [1, 7, 30]:
        df[f"lag_{lag}"] = df.groupby(group_col)[target_col].shift(lag)

    group_target = df.groupby(group_col)[target_col]
    df["rolling_mean_7"] = group_target.shift(1).rolling(7).mean()
    df["rolling_std_7"] = group_target.shift(1).rolling(7).std()

    return df


def prepare_features(df, target_col="sales"):
    logger = setup_logging()
    df = df.copy()
    df = add_date_features(df)
    df = add_holiday_feature(df)
    df = add_lag_rolling_features(df, target_col=target_col, group_col="state")
    df = df.dropna().reset_index(drop=True)
    logger.info("Feature engineering completed with %d rows and %d columns", df.shape[0], df.shape[1])
    return df


def get_feature_columns():
    return [
        "day_of_week",
        "month",
        "holiday_flag",
        "lag_1",
        "lag_7",
        "lag_30",
        "rolling_mean_7",
        "rolling_std_7",
    ]

