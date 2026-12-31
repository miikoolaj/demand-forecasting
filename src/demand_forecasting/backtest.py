"""Refit every model at each cutoff, forecast from weekly origins and store the forecasts.

Forecasting is slow and scoring is fast, so they are separate steps: `accuracy` and the inventory
simulation both read the stored arrays.
"""

import time
from pathlib import Path

import numpy as np
import pandas as pd

from demand_forecasting import config, metrics
from demand_forecasting.data import Panel
from demand_forecasting.models import Forecaster

ALL_CUTOFFS = config.VALIDATION_CUTOFFS + config.TEST_CUTOFFS


def origins_after(cutoff: int) -> list[int]:
    """The refit day and the three following weeks."""
    return [cutoff + config.ORIGIN_STEP * i for i in range(config.HORIZON // config.ORIGIN_STEP)]


def run(model: Forecaster, panel: Panel, cutoffs: tuple[int, ...] = ALL_CUTOFFS) -> dict[int, np.ndarray]:
    """Forecasts by origin, each of shape (series, 28)."""
    forecasts = {}
    for cutoff in cutoffs:
        started = time.perf_counter()
        model.fit(panel, cutoff)
        fitted = time.perf_counter()
        for origin in origins_after(cutoff):
            forecasts[origin] = model.predict(panel, origin)
        print(
            f"{model.name}: cutoff {cutoff}, fit {fitted - started:.0f} s, "
            f"forecast {time.perf_counter() - fitted:.0f} s",
            flush=True,
        )
    return forecasts


def save(forecasts: dict[int, np.ndarray], name: str, directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    arrays: dict = {str(origin): values for origin, values in forecasts.items()}
    np.savez(directory / f"{name}.npz", **arrays)


def load(name: str, directory: Path) -> dict[int, np.ndarray]:
    with np.load(directory / f"{name}.npz") as stored:
        return {int(origin): stored[origin] for origin in stored.files}


def accuracy(panel: Panel, forecasts: dict[int, np.ndarray], cutoffs: tuple[int, ...]) -> dict[str, float]:
    """Scores averaged over the cutoffs. `wape_10_days` is the error of the total an order has to cover."""
    protection = config.REVIEW_DAYS + config.LEAD_TIME_DAYS
    rows = []
    for cutoff in cutoffs:
        actual = panel.sales[:, cutoff : cutoff + config.HORIZON]
        forecast = forecasts[cutoff]
        rows.append(
            {
                "wrmsse": metrics.wrmsse(
                    actual, forecast, panel.sales[:, :cutoff], panel.revenue_weights(cutoff)
                ),
                "wape": metrics.wape(actual, forecast),
                "wape_10_days": metrics.wape(
                    actual[:, :protection].sum(axis=1), forecast[:, :protection].sum(axis=1)
                ),
                "bias": metrics.bias(actual, forecast),
            }
        )
    return {str(k): float(v) for k, v in pd.DataFrame(rows).mean().items()}
