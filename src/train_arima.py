import warnings
import numpy as np
from statsmodels.tsa.statespace.sarimax import SARIMAX


def tune_sarima(series, seasonal_period=7):
    best_score = np.inf
    best_result = None
    best_order = None
    best_seasonal = None
    series = series.dropna()

    if len(series) < 60:
        model = SARIMAX(series, order=(1, 1, 1), seasonal_order=(1, 1, 1, seasonal_period), enforce_stationarity=False, enforce_invertibility=False)
        return model.fit(disp=False)

    p_values = [0, 1]
    q_values = [0, 1]
    d_values = [1]
    P_values = [0, 1]
    D_values = [1]
    Q_values = [0, 1]

    for p in p_values:
        for d in d_values:
            for q in q_values:
                for P in P_values:
                    for D in D_values:
                        for Q in Q_values:
                            try:
                                with warnings.catch_warnings():
                                    warnings.filterwarnings("ignore")
                                    model = SARIMAX(
                                        series,
                                        order=(p, d, q),
                                        seasonal_order=(P, D, Q, seasonal_period),
                                        enforce_stationarity=False,
                                        enforce_invertibility=False,
                                    )
                                    result = model.fit(disp=False)
                                if result.bic < best_score:
                                    best_score = result.bic
                                    best_result = result
                                    best_order = (p, d, q)
                                    best_seasonal = (P, D, Q, seasonal_period)
                            except Exception:
                                continue

    if best_result is None:
        fallback = SARIMAX(series, order=(1, 1, 1), seasonal_order=(1, 1, 1, seasonal_period), enforce_stationarity=False, enforce_invertibility=False)
        return fallback.fit(disp=False)

    return best_result


def forecast_sarima(model, steps):
    forecast = model.get_forecast(steps=steps)
    return forecast.predicted_mean
