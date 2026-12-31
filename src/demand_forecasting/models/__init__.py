"""Forecasting models behind one small interface."""

from collections.abc import Callable
from typing import Protocol

import numpy as np

from demand_forecasting.data import Panel


class Forecaster(Protocol):
    name: str

    def fit(self, panel: Panel, cutoff: int) -> None:
        """Learn from the first `cutoff` days only."""

    def predict(self, panel: Panel, origin: int) -> np.ndarray:
        """Expected units per day for the 28 days after `origin`: (series, 28)."""


def create(name: str) -> Forecaster:
    """Build a model by name. Imports are local, so PyTorch is needed only by the models that use it."""

    def lstm() -> Forecaster:
        from demand_forecasting.models.neural import NeuralForecaster

        return NeuralForecaster("lstm")

    def conv() -> Forecaster:
        from demand_forecasting.models.neural import NeuralForecaster

        return NeuralForecaster("conv")

    def chronos() -> Forecaster:
        from demand_forecasting.models.chronos import ChronosForecaster

        return ChronosForecaster()

    def boosting() -> Forecaster:
        from demand_forecasting.models.boosting import LightGBMForecaster

        return LightGBMForecaster()

    def boosting_raw() -> Forecaster:
        from demand_forecasting.models.boosting import LightGBMForecaster

        return LightGBMForecaster(missed_units=float("inf"), name="lightgbm_raw")

    from demand_forecasting.models.baselines import ExponentialSmoothing, SeasonalNaive, WeekdayAverage

    factories: dict[str, Callable[[], Forecaster]] = {
        "seasonal_naive": SeasonalNaive,
        "weekday_average": WeekdayAverage,
        "smoothing": ExponentialSmoothing,
        "lightgbm": boosting,
        "lightgbm_raw": boosting_raw,
        "lstm": lstm,
        "conv": conv,
        "chronos": chronos,
    }
    return factories[name]()


MODEL_NAMES = (
    "seasonal_naive", "weekday_average", "smoothing", "lightgbm", "lightgbm_raw", "lstm", "conv", "chronos",
)  # fmt: skip
