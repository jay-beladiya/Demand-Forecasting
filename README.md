# Demand Forecasting and Inventory Planning

Daily product-demand forecasting turned into inventory decisions: safety
stock, reorder point and order quantity.

**v2 (current)** fixes the original notebook's core problem — it fitted a
model to the whole series and never measured whether the forecast was any
good. v2 evaluates on a chronological holdout against baselines, uses weekly
seasonality, and computes inventory with the textbook formulas, all in a
small tested `src/` package. The original notebook is replaced by a slim
`main.ipynb` that calls the package (3.8 MB of embedded chart output removed).

## Data

`demand_inventory.csv` — 62 days of daily demand for one product
(2023-06-01 to 2023-08-01), with the inventory level. Two honest caveats:

- 62 days is a *short* series — enough to estimate weekly seasonality
  (period 7), not annual patterns. Treat the numbers below as a methods
  demonstration on real-shaped data, not a production forecast.
- Recorded inventory reaches zero on 2023-07-17 and stays there while demand
  continues — the series contains a stockout period, which is exactly the
  failure the inventory layer below is meant to prevent.

## Holdout results (last 14 days, never seen in fitting)

| Model | MAE | RMSE | MAPE | sMAPE |
|---|---|---|---|---|
| ETS (Holt-Winters, weekly seasonal) | **42.0** | **51.0** | 46.2% | 35.8% |
| SARIMAX (1,1,1)(1,1,1,7) | 45.3 | 52.3 | 51.4% | 38.3% |
| Seasonal naive (last week repeated) | 51.9 | 62.7 | 55.7% | 41.8% |

Daily demand averages ~123 units with a standard deviation of ~45, so even
the best model has wide daily error bars — the value is in the *level* for
planning, and both real models clearly beat the naive baseline. Full table:
`outputs/holdout_metrics.csv`; 14-day forward forecast from the winner:
`outputs/forecast_next_14d.csv`.

## Inventory decisions

From the last 4 weeks of demand (mean ≈ 123/day, σ ≈ 45/day), with a
7-day lead time and a 95% service level (parameters in `src/inventory.py`
and `src/run.py`):

| Quantity | Value | Formula |
|---|---|---|
| Safety stock | ≈ 191 units | z(0.95) × σ × √lead time |
| Reorder point | ≈ 1,053 units | mean daily demand × lead time + safety stock |
| Order quantity (EOQ) | ≈ 1,499 units | √(2 × annual demand × order cost / holding cost) |

v1 computed a "z-score" from a percentile of its own forecast and hard-coded
the starting inventory; v2's numbers come from the standard formulas with
every assumption stated.

## Run it

```bash
pip install -r requirements.txt
PYTHONPATH=src python src/run.py   # holdout table + forecast + inventory plan -> outputs/
pytest tests/                      # 4 unit tests for the inventory formulas
```

## Layout

```
src/forecast.py    load, baselines, SARIMAX, holdout evaluation
src/inventory.py   safety stock / reorder point / EOQ (textbook formulas)
src/run.py         end-to-end: evaluate, refit winner, forecast, plan
tests/             pytest unit tests for the inventory math
main.ipynb         slim walkthrough notebook (calls src/)
outputs/           holdout metrics, forward forecast, summary (regenerated)
```

## Limitations

One product, 62 days, no promotions/price/seasonality beyond weekly, and a
stockout-contaminated tail (recorded demand after inventory hit zero may
understate true demand). A longer, multi-product dataset is the natural next
step; the pipeline is written so only the CSV needs to change.
