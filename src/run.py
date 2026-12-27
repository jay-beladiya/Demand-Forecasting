"""Run the holdout comparison, refit the winner on all data, forecast ahead,
and turn the forecast into inventory decisions. Writes outputs/ files."""
import json

import pandas as pd

from forecast import load_series, run_holdout, sarimax_forecast, ets_forecast, seasonal_naive
from inventory import plan

HOLDOUT = 14
HORIZON = 14


def main() -> None:
    series = load_series()
    table = run_holdout(series, holdout=HOLDOUT)
    table.to_csv("outputs/holdout_metrics.csv", index=False)
    print(table.to_string(index=False))

    winner = table.iloc[0]["model"]
    fitters = {"seasonal_naive": seasonal_naive, "ets_holt_winters": ets_forecast,
               "sarimax_weekly": sarimax_forecast}
    ahead = fitters[winner](series, HORIZON)
    future_idx = pd.date_range(series.index[-1] + pd.Timedelta(days=1), periods=HORIZON, freq="D")
    fc = pd.DataFrame({"date": future_idx.strftime("%Y-%m-%d"),
                       "forecast_demand": [round(float(v), 1) for v in ahead]})
    fc.to_csv("outputs/forecast_next_14d.csv", index=False)

    recent = series.iloc[-28:]  # last 4 weeks describe current demand level/variability
    decisions = plan(mean_daily_demand=float(recent.mean()), sigma_daily=float(recent.std(ddof=1)))
    summary = {"winner_model": winner, "holdout_days": HOLDOUT,
               "forecast_horizon_days": HORIZON, **decisions}
    with open("outputs/summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(summary)


if __name__ == "__main__":
    main()
