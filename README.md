# Demand Forecasting

Product demand forecasting and inventory planning from daily sales data: explore demand and inventory over time, fit a seasonal time-series model, forecast future demand, and turn the forecast into reorder decisions.

## Data

`demand_inventory.csv` — daily records starting 2023-06-01 with columns:

| Column | Meaning |
|---|---|
| `Date` | Day |
| `Product_ID` | Product identifier (e.g. `P1`) |
| `Demand` | Units demanded that day |
| `Inventory` | Units in stock |

## Approach (`main.ipynb`)

1. **Exploration** — Plotly and Matplotlib charts of demand and inventory over time.
2. **Seasonality checks** — autocorrelation (ACF) and partial autocorrelation (PACF) plots from statsmodels to choose model orders.
3. **Forecasting** — SARIMAX seasonal time-series model (`statsmodels.tsa.statespace.sarimax`) fitted to the demand series and projected over future dates.
4. **Inventory decisions** — from the forecast distribution and a chosen service level, compute safety stock, reorder point, order quantity, and stockout cost against current inventory and lead time.

## Run

```bash
pip install pandas numpy plotly matplotlib statsmodels jupyter
jupyter notebook main.ipynb
```

Then run all cells. The notebook reads `demand_inventory.csv` from the repository root.

## Tech stack

Python, pandas, NumPy, statsmodels (SARIMAX), Plotly, Matplotlib.
