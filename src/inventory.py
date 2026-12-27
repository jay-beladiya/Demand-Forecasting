"""Textbook inventory decisions from a demand forecast.

v1 derived a 'z-score' from a percentile of the forecast itself, which is
not a service level. v2 uses the standard formulas:

    safety stock  = z(service level) * sigma_daily * sqrt(lead_time_days)
    reorder point = mean_daily_demand * lead_time_days + safety stock
    order quantity (EOQ) = sqrt(2 * annual_demand * order_cost / holding_cost)
"""
from scipy.stats import norm


def safety_stock(sigma_daily: float, lead_time_days: float, service_level: float = 0.95) -> float:
    z = float(norm.ppf(service_level))
    return z * sigma_daily * (lead_time_days ** 0.5)


def reorder_point(mean_daily_demand: float, lead_time_days: float,
                  sigma_daily: float, service_level: float = 0.95) -> float:
    return mean_daily_demand * lead_time_days + safety_stock(sigma_daily, lead_time_days, service_level)


def eoq(annual_demand: float, order_cost: float, holding_cost_per_unit_year: float) -> float:
    return (2 * annual_demand * order_cost / holding_cost_per_unit_year) ** 0.5


def plan(mean_daily_demand: float, sigma_daily: float, lead_time_days: float = 7,
         service_level: float = 0.95, order_cost: float = 50.0,
         holding_cost_per_unit_year: float = 2.0) -> dict:
    ss = safety_stock(sigma_daily, lead_time_days, service_level)
    rop = reorder_point(mean_daily_demand, lead_time_days, sigma_daily, service_level)
    q = eoq(mean_daily_demand * 365, order_cost, holding_cost_per_unit_year)
    return {
        "service_level": service_level,
        "lead_time_days": lead_time_days,
        "safety_stock_units": round(ss, 1),
        "reorder_point_units": round(rop, 1),
        "eoq_units": round(q, 1),
    }
