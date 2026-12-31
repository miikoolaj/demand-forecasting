"""Three baselines a planner could build in a spreadsheet."""

import numpy as np

from demand_forecasting import config
from demand_forecasting.data import Panel


class SeasonalNaive:
    """Next week will look like last week."""

    name = "seasonal_naive"

    def fit(self, panel: Panel, cutoff: int) -> None:
        pass

    def predict(self, panel: Panel, origin: int) -> np.ndarray:
        last_week = panel.sales[:, origin - 7 : origin]
        return np.tile(last_week, config.HORIZON // 7)


class WeekdayAverage:
    """Four-week average of each product, shaped by the weekday pattern of its store and department."""

    name = "weekday_average"

    def fit(self, panel: Panel, cutoff: int) -> None:
        pass

    def level(self, panel: Panel, origin: int) -> np.ndarray:
        """Expected units on an average day, one number per series."""
        return panel.sales[:, origin - 28 : origin].mean(axis=1)

    def predict(self, panel: Panel, origin: int) -> np.ndarray:
        recent = panel.sales[:, origin - 56 : origin].reshape(panel.n_series, 8, 7).sum(axis=1)
        groups = panel.items.groupby(["store_id", "dept_id"]).ngroup().to_numpy()
        totals = np.zeros((groups.max() + 1, 7))
        np.add.at(totals, groups, recent)
        # Position 0 is the weekday of the first forecast day, because 56 is a multiple of 7.
        profile = totals / np.maximum(totals.mean(axis=1, keepdims=True), 1e-9)
        week = self.level(panel, origin)[:, None] * profile[groups]
        return np.tile(week, config.HORIZON // 7).astype(np.float32)


class ExponentialSmoothing(WeekdayAverage):
    """The same weekday pattern on a level in which every older day counts a little less."""

    name = "smoothing"

    def __init__(self, alpha: float = 0.05):  # the best of 0.03, 0.05 and 0.08 on the validation windows
        self.params = {"alpha": alpha}
        self.weights = (1 - alpha) ** np.arange(364)[::-1]

    def level(self, panel: Panel, origin: int) -> np.ndarray:
        return panel.sales[:, origin - 364 : origin] @ (self.weights / self.weights.sum())
