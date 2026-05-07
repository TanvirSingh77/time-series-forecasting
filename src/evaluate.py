import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error


def calculate_metrics(y_true, y_pred):
    y_true = np.array(y_true).astype(float)
    y_pred = np.array(y_pred).astype(float)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae = mean_absolute_error(y_true, y_pred)
    with np.errstate(divide="ignore", invalid="ignore"):
        mape = np.mean(np.abs((y_true - y_pred) / np.where(y_true == 0, 1, y_true))) * 100
    return {"rmse": float(rmse), "mae": float(mae), "mape": float(mape)}


def compile_metrics(metrics_list):
    results = []
    for metric in metrics_list:
        record = {
            "state": metric["state"],
            "model": metric["model"],
            "rmse": metric["rmse"],
            "mae": metric["mae"],
            "mape": metric["mape"],
        }
        results.append(record)
    return pd.DataFrame(results)


def select_best_model(metrics_df):
    grouped = metrics_df.groupby("model")["rmse"].mean().reset_index()
    best_row = grouped.sort_values("rmse").iloc[0]
    return best_row["model"], grouped
