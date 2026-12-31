"""From the stored plan to an order proposal. No model runs here."""

import json
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path

import numpy as np

from demand_forecasting import config
from demand_forecasting.inventory import PROTECTION_DAYS, order_up_to


@dataclass
class Proposal:
    forecast: float  # expected sales until the delivery after next
    target_level: int  # forecast plus safety margin, in whole units
    order: int


class Planner:
    def __init__(self, folder: Path = config.PLAN_DIR):
        if not (folder / "plan.npz").exists():
            raise FileNotFoundError(f"No plan in {folder}/. Run `demand plan` first.")
        with np.load(folder / "plan.npz") as plan:
            self.forecasts, self.spread = plan["forecast"], plan["spread"]
            self.service_levels, self.margin = plan["service_level"], plan["margin"]
            keys = zip(plan["store"].tolist(), plan["item"].tolist(), strict=True)
            self.row = {key: i for i, key in enumerate(keys)}
        self.info = json.loads((folder / "info.json").read_text())
        self.first_day = date.fromisoformat(self.info["first_day_of_forecast"])

    def daily_forecast(self, store: str, item: str, days: int) -> dict[str, float]:
        values = self.forecasts[self.row[store, item], :days]
        return {str(self.first_day + timedelta(days=i)): round(float(v), 2) for i, v in enumerate(values)}

    def propose_order(
        self, store: str, item: str, on_hand: int, on_the_way: int, service_level: float
    ) -> Proposal:
        i = self.row[store, item]
        forecast = self.forecasts[i, :PROTECTION_DAYS].sum()
        factor = float(np.interp(service_level, self.service_levels, self.margin))
        level = int(order_up_to(forecast, self.spread[i], factor))
        return Proposal(
            forecast=round(float(forecast), 2),
            target_level=level,
            order=max(level - on_hand - on_the_way, 0),
        )
