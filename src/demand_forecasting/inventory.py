"""What a forecast is worth: stock needed to reach a given availability.

Every store orders once a week and the delivery comes three days later. An order therefore has to
last until the next delivery, ten days ahead. The rule is "order up to": bring stock on hand plus
stock on the way to a level that covers the ten-day forecast and a safety margin.

The margin is learned from the model's own past errors, in the same way for every model. The
comparison then shows the value of the forecast, not of a cleverer margin.
"""

from __future__ import annotations

from dataclasses import dataclass
from statistics import NormalDist
from typing import TYPE_CHECKING

import numpy as np

from demand_forecasting import config

if TYPE_CHECKING:  # the API uses this module without pandas
    from demand_forecasting.data import Panel

PROTECTION_DAYS = config.REVIEW_DAYS + config.LEAD_TIME_DAYS
TEST_PERIOD = (config.TEST_CUTOFFS[0], config.TEST_CUTOFFS[-1] + config.HORIZON)
VALIDATION_PERIOD = (config.VALIDATION_CUTOFFS[-1], config.TEST_CUTOFFS[0])


def spread(panel: Panel, origin: int, days: int) -> np.ndarray:
    """Typical size of the ten-day error of each series, from the variability of its recent sales."""
    daily_variance = panel.sales[:, origin - days : origin].var(axis=1)
    return np.sqrt(PROTECTION_DAYS * daily_variance + 1)


def order_up_to(forecast: np.ndarray, spread: np.ndarray, factor: float) -> np.ndarray:
    """Forecast plus margin in whole units."""
    return np.ceil(np.maximum(forecast + factor * spread, 0) - 1e-6)


class SafetyMargin:
    """Past errors divided by the spread of their series. Their quantiles replace the normal curve."""

    def __init__(self, forecast: np.ndarray, actual: np.ndarray, spread: np.ndarray):
        self.errors = np.sort((actual - forecast) / spread)

    def factor(self, service_level: float) -> float:
        """How many spreads above the forecast cover the demand with the given probability."""
        return float(np.quantile(self.errors, service_level))


def ten_day_total(values: np.ndarray, start: int = 0) -> np.ndarray:
    return values[:, start : start + PROTECTION_DAYS].sum(axis=1)


def calibrate(panel: Panel, forecasts: dict[int, np.ndarray], before: int) -> SafetyMargin:
    """Learn the margin from origins whose ten days ended before the given day."""
    known = [o for o in sorted(forecasts) if o + PROTECTION_DAYS <= before]
    return SafetyMargin(
        forecast=np.concatenate([ten_day_total(forecasts[o]) for o in known]),
        actual=np.concatenate([ten_day_total(panel.sales, o) for o in known]),
        spread=np.concatenate([spread(panel, o, days=182) for o in known]),
    )


def textbook_level(panel: Panel, forecast: np.ndarray, origin: int, service_level: float) -> np.ndarray:
    """Forecast + z * daily standard deviation over four weeks * sqrt(days). Assumes normal errors."""
    deviation = panel.sales[:, origin - 28 : origin].std(axis=1) * np.sqrt(PROTECTION_DAYS)
    return np.ceil(np.maximum(forecast + NormalDist().inv_cdf(service_level) * deviation, 0) - 1e-6)


@dataclass
class Outcome:
    """Daily results, all of shape (series, days)."""

    sold: np.ndarray
    lost: np.ndarray
    stock: np.ndarray  # at the end of the day


def simulate(demand: np.ndarray, levels: list[np.ndarray], lead_time: int = config.LEAD_TIME_DAYS) -> Outcome:
    """Run the weekly ordering cycle. `levels[k]` is the order-up-to level decided before week k.

    The first level is the starting stock. Demand that cannot be served is lost, not postponed.
    """
    n, days = demand.shape
    on_hand = levels[0].astype(float)
    arrivals = np.zeros((n, days + lead_time + 1))
    sold, stock = np.zeros((n, days)), np.zeros((n, days))
    for day in range(days):
        week, weekday = divmod(day, config.REVIEW_DAYS)
        if weekday == 0 and week > 0:
            on_the_way = arrivals[:, day:].sum(axis=1)
            arrivals[:, day + lead_time] += np.maximum(levels[week] - on_hand - on_the_way, 0)
        on_hand = on_hand + arrivals[:, day]
        sold[:, day] = np.minimum(on_hand, demand[:, day])
        on_hand = on_hand - sold[:, day]
        stock[:, day] = on_hand
    return Outcome(sold=sold, lost=demand - sold, stock=stock)


def replay(
    panel: Panel,
    forecasts: dict[int, np.ndarray],
    service_level: float,
    period: tuple[int, int] = TEST_PERIOD,
    textbook: bool = False,
) -> Outcome:
    """Order week by week through the period. The week before it is a warm-up, left out of the result."""
    start, end = period
    first = start - config.REVIEW_DAYS
    margin = calibrate(panel, forecasts, before=first)
    levels = []
    for origin in range(first, end, config.REVIEW_DAYS):
        forecast = ten_day_total(forecasts[origin])
        if textbook:
            levels.append(textbook_level(panel, forecast, origin, service_level))
        else:
            levels.append(
                order_up_to(forecast, spread(panel, origin, days=182), margin.factor(service_level))
            )
    outcome = simulate(panel.sales[:, first:end], levels)
    keep = slice(config.REVIEW_DAYS, None)
    return Outcome(outcome.sold[:, keep], outcome.lost[:, keep], outcome.stock[:, keep])
