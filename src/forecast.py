"""Forecasting with an honest chronological holdout.

v1 fitted SARIMAX on the full series and never measured accuracy. v2 holds
out the last `holdout` days, compares SARIMAX against seasonal-naive and ETS
baselines on that holdout, and only then refits the winner on all data for
the forward forecast.
"""
import warnings

import numpy as np
import pandas as pd
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.statespace.sarimax import SARIMAX

warnings.filterwarnings("ignore")

SEASON = 7  # weekly seasonality on daily data


def load_series(path: str = "demand_inventory.csv") -> pd.Series:
    df = pd.read_csv(path, parse_dates=["Date"])
    s = df.set_index("Date")["Demand"].asfreq("D")
    return s.astype(float)


def seasonal_naive(train: pd.Series, horizon: int, season: int = SEASON) -> np.ndarray:
    last_week = train.iloc[-season:].to_numpy()
    reps = int(np.ceil(horizon / season))
    return np.tile(last_week, reps)[:horizon]


def ets_forecast(train: pd.Series, horizon: int) -> np.ndarray:
    model = ExponentialSmoothing(train, trend="add", seasonal="add",
                                 seasonal_periods=SEASON).fit(optimized=True)
    return np.asarray(model.forecast(horizon), dtype=float)


def sarimax_forecast(train: pd.Series, horizon: int) -> np.ndarray:
    model = SARIMAX(train, order=(1, 1, 1), seasonal_order=(1, 1, 1, SEASON),
                    enforce_stationarity=False, enforce_invertibility=False).fit(disp=False)
    return np.asarray(model.forecast(horizon), dtype=float)


def metrics(actual: np.ndarray, predicted: np.ndarray) -> dict:
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    err = actual - predicted
    mae = float(np.mean(np.abs(err)))
    mape = float(np.mean(np.abs(err) / np.maximum(np.abs(actual), 1e-9)) * 100)
    smape = float(np.mean(2 * np.abs(err) / (np.abs(actual) + np.abs(predicted))) * 100)
    rmse = float(np.sqrt(np.mean(err ** 2)))
    return {"MAE": round(mae, 2), "RMSE": round(rmse, 2),
            "MAPE_%": round(mape, 2), "sMAPE_%": round(smape, 2)}


def run_holdout(series: pd.Series, holdout: int = 14) -> pd.DataFrame:
    train, test = series.iloc[:-holdout], series.iloc[-holdout:]
    forecasts = {
        "seasonal_naive": seasonal_naive(train, holdout),
        "ets_holt_winters": ets_forecast(train, holdout),
        "sarimax_weekly": sarimax_forecast(train, holdout),
    }
    rows = [{"model": name, **metrics(test.to_numpy(), fc)} for name, fc in forecasts.items()]
    return pd.DataFrame(rows).sort_values("MAE").reset_index(drop=True)
