"""Compare models by accuracy and by the stock they need."""

from dataclasses import dataclass

import numpy as np

from demand_forecasting import config
from demand_forecasting.data import Panel
from demand_forecasting.inventory import TEST_PERIOD, replay

SERVICE_LEVELS = (
    0.4, 0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.93, 0.95, 0.97, 0.98, 0.99, 0.995, 0.998, 0.999, 0.9995,
)  # fmt: skip


@dataclass
class Frontier:
    """Stock and sales for growing service levels, summed per product: (service levels, products)."""

    stock_value: np.ndarray  # average over the test days, at selling prices
    sold: np.ndarray
    demand: np.ndarray

    def curve(self, weights: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
        """Share of demand served and total stock value, one point per service level."""
        w = np.ones(self.sold.shape[1]) if weights is None else weights
        return self.sold @ w / (self.demand @ w), self.stock_value @ w

    def stock_at(self, fill_rate: float, weights: np.ndarray | None = None) -> float:
        """Stock value needed to serve the given share of demand, interpolated between points."""
        served, stock = self.curve(weights)
        if not served[0] <= fill_rate <= served[-1]:
            raise ValueError(f"Fill rate {fill_rate} is outside {served[0]:.3f}-{served[-1]:.3f}")
        return float(np.interp(fill_rate, served, stock))


def frontier(
    panel: Panel,
    forecasts: dict[int, np.ndarray],
    period: tuple[int, int] = TEST_PERIOD,
    textbook: bool = False,
) -> Frontier:
    price = np.nan_to_num(panel.price[:, slice(*period)])
    product = panel.items.groupby("item_id").ngroup().to_numpy()
    rows = []
    for level in SERVICE_LEVELS:
        outcome = replay(panel, forecasts, level, period, textbook)
        per_series = (
            (outcome.stock * price).mean(axis=1),
            outcome.sold.sum(axis=1),
            (outcome.sold + outcome.lost).sum(axis=1),
        )
        rows.append([np.bincount(product, weights=values) for values in per_series])
    stacked: np.ndarray = np.array(rows)
    return Frontier(stacked[:, 0], stacked[:, 1], stacked[:, 2])


def stock_change(
    model: Frontier, reference: Frontier, fill_rate: float, draws: int = 1000
) -> tuple[float, float, float]:
    """Relative difference in stock at the same fill rate, with a 95% bootstrap interval.

    Whole products are resampled, because the same product in three stores is not independent.
    """

    def change(weights: np.ndarray | None = None) -> float:
        return model.stock_at(fill_rate, weights) / reference.stock_at(fill_rate, weights) - 1

    rng = np.random.default_rng(config.SEED)
    n = model.sold.shape[1]
    samples = [change(np.bincount(rng.integers(n, size=n), minlength=n)) for _ in range(draws)]
    low, high = np.quantile(samples, [0.025, 0.975])
    return change(), float(low), float(high)
