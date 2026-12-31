"""A small artificial panel, so the tests need neither the M5 download nor a GPU."""

import numpy as np
import pandas as pd
import pytest

from demand_forecasting.data import Panel


def make_panel(n_items: int = 12, n_days: int = 620, seed: int = 0) -> Panel:
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2014-01-01", periods=n_days + 28)
    items = pd.DataFrame(
        [
            {
                "item_id": f"FOODS_{i % 2 + 1}_{i:03d}",
                "dept_id": f"FOODS_{i % 2 + 1}",
                "cat_id": "FOODS",
                "store_id": store,
                "state_id": store[:2],
            }
            for store in ("CA_1", "TX_1")
            for i in range(n_items)
        ]
    )
    level = rng.gamma(2.0, 1.5, len(items))[:, None]
    weekly = 1 + 0.5 * (dates.day_of_week.to_numpy() >= 5)
    calendar = pd.DataFrame(
        {
            "date": dates,
            "weekday": dates.day_of_week,
            "month": dates.month,
            "day": dates.day,
            "event_type": np.where(dates.day_of_year == 359, "National", "none"),
            "snap_CA": (dates.day <= 10).astype(int),
            "snap_TX": (dates.day % 2 == 0).astype(int),
        }
    )
    return Panel(
        items=items,
        sales=rng.poisson(level * weekly[:n_days]).astype(np.float32),
        price=np.repeat(rng.uniform(1, 9, len(items))[:, None], len(dates), axis=1).astype(np.float32),
        calendar=calendar,
    )


@pytest.fixture(scope="session")
def panel() -> Panel:
    return make_panel()
