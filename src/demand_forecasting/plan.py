"""The nightly job: forecast every product once and store everything an order needs.

The forecasting model runs only here. The API reads the result, so its image needs no machine learning
library, and the most accurate model costs no more to serve than the simplest one.
"""

import json
from pathlib import Path

import numpy as np

from demand_forecasting import backtest, config, inventory
from demand_forecasting.data import Panel
from demand_forecasting.models import Forecaster

SERVICE_LEVELS = np.linspace(0.5, 0.995, 100)


def make(model: Forecaster, panel: Panel, folder: Path = config.PLAN_DIR) -> dict[str, str | int]:
    """The margin comes from the backtest of the last three cutoffs, the forecast from all days."""
    cutoffs = tuple(panel.n_days - config.HORIZON * k for k in (3, 2, 1))
    margin = inventory.calibrate(panel, backtest.run(model, panel, cutoffs), before=panel.n_days)
    model.fit(panel, panel.n_days)
    folder.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        folder / "plan.npz",
        store=panel.items["store_id"].to_numpy(dtype=str),
        item=panel.items["item_id"].to_numpy(dtype=str),
        forecast=model.predict(panel, panel.n_days).round(3),
        spread=inventory.spread(panel, panel.n_days, days=182).astype(np.float32),
        service_level=SERVICE_LEVELS,
        margin=np.array([margin.factor(level) for level in SERVICE_LEVELS]),
    )
    dates = panel.calendar["date"]
    info: dict[str, str | int] = {
        "model": model.name,
        "series": panel.n_series,
        "last_day_of_sales": str(dates.iloc[panel.n_days - 1].date()),
        "first_day_of_forecast": str(dates.iloc[panel.n_days].date()),
    }
    (folder / "info.json").write_text(json.dumps(info, indent=2) + "\n")
    return info
