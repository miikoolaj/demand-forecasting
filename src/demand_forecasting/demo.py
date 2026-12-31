"""Data for the page in docs/: products of each store as they looked on the last test cutoff.

The forecast shown there was made without the four weeks that follow, so a visitor can compare it with
what the store really sold.
"""

import json
from pathlib import Path

import numpy as np

from demand_forecasting import backtest, config, evaluate, inventory
from demand_forecasting.data import Panel

HISTORY = 56
BEST_SELLERS, OTHERS = 200, 100  # products per store
SERVED = np.arange(0.88, 0.9801, 0.005)
MODELS = ("smoothing", "lightgbm", "chronos")
SERVICE_LEVELS = np.linspace(0.7, 0.99, 30)


def build(panel: Panel, forecast_dir: Path, folder: Path = Path("docs")) -> int:
    cutoff = config.TEST_CUTOFFS[-1]
    forecasts = {name: backtest.load(name, forecast_dir) for name in MODELS}
    margin = inventory.calibrate(panel, forecasts["chronos"], before=cutoff)
    spread = inventory.spread(panel, cutoff, days=182)

    products = []
    for store in config.STORES:
        rows = np.flatnonzero(panel.items["store_id"] == store)
        ranked = rows[np.argsort(-panel.sales[rows, cutoff - HISTORY : cutoff].sum(axis=1), kind="stable")]
        slower = ranked[BEST_SELLERS:]
        slower = slower[panel.sales[slower, cutoff - HISTORY : cutoff].sum(axis=1) > 0]
        for i in np.concatenate([ranked[:BEST_SELLERS], slower[:: len(slower) // OTHERS][:OTHERS]]):
            products.append(
                {
                    "store": store,
                    "item": str(panel.items["item_id"][i]),
                    "spread": round(float(spread[i]), 3),
                    "sales": panel.sales[i, cutoff - HISTORY : cutoff + config.HORIZON].astype(int).tolist(),
                    "forecast": [round(float(v), 2) for v in forecasts["chronos"][cutoff][i]],
                }
            )

    frontiers = {name: evaluate.frontier(panel, forecasts[name]) for name in MODELS}
    data = {
        "history": HISTORY,
        "firstDay": str(panel.calendar["date"][cutoff - HISTORY].date()),
        "coveredDays": inventory.PROTECTION_DAYS,
        "serviceLevels": [round(float(s), 2) for s in SERVICE_LEVELS],
        "margin": [round(margin.factor(s), 4) for s in SERVICE_LEVELS],
        "served": [round(float(s), 3) for s in SERVED],
        "stock": {name: [round(f.stock_at(s)) for s in SERVED] for name, f in frontiers.items()},
        "products": products,
    }
    folder.mkdir(exist_ok=True)
    text = json.dumps(data, separators=(",", ":"))
    # A script instead of JSON, so that the page also works when opened from the disk.
    (folder / "data.js").write_text(f"window.DEMO = {text};\n", encoding="utf-8")
    return len(products)
