"""Features for the tree model.

Everything is computed "as of" an origin: the number of days already observed. Sales are cut at the
origin before any calculation, so a feature cannot use the future by mistake. Calendar and prices of
the target day are allowed, because a store knows its own calendar and price plan in advance.
"""

import numpy as np
import pandas as pd

from demand_forecasting import config
from demand_forecasting.data import Panel

CATEGORICAL = ["store", "dept", "weekday", "month", "event"]
# Limits of 5, 10 and 20 units all helped on the validation windows, and 20 helped most.
MISSED_UNITS = 20


def same_weekday_lag(origin: int, horizon_day: int, weeks_back: int = 1) -> int:
    """Column of the n-th last observed day that has the same weekday as the target day.

    The target day is column `origin + horizon_day - 1`.
    """
    weeks_to_skip = (horizon_day - 1) // 7 + weeks_back
    return origin + horizon_day - 1 - 7 * weeks_to_skip


def hide_empty_shelves(
    sales: np.ndarray, missed_units: float = MISSED_UNITS, pace_days: int = 28
) -> np.ndarray:
    """Replace long runs of zeros with NaN, as if those days had not been recorded.

    M5 does not mark days with an empty shelf. A run of zeros counts as one when it lasts at least a
    week and the product would have sold `missed_units` or more in that time, at the slower of its paces
    in the four weeks before and after. A run is therefore recognised four weeks after it ends.
    """
    edges = np.diff(np.pad(sales == 0, ((0, 0), (1, 1))).astype(np.int8), axis=1)
    rows, starts = np.nonzero(edges == 1)
    ends = np.nonzero(edges == -1)[1]
    inside = (starts >= pace_days) & (ends + pace_days <= sales.shape[1]) & (ends - starts >= 7)
    rows, starts, ends = rows[inside], starts[inside], ends[inside]

    total = np.pad(np.cumsum(sales, axis=1, dtype=np.float64), ((0, 0), (1, 0)))
    before = total[rows, starts] - total[rows, starts - pace_days]
    after = total[rows, ends + pace_days] - total[rows, ends]
    missed = np.minimum(before, after) / pace_days * (ends - starts) >= missed_units

    marks = np.zeros((len(sales), sales.shape[1] + 1), dtype=np.int8)
    marks[rows[missed], starts[missed]] = 1
    marks[rows[missed], ends[missed]] = -1
    return np.where(np.cumsum(marks[:, :-1], axis=1) > 0, np.nan, sales).astype(np.float32)


def _days_since_last_sale(history: np.ndarray) -> np.ndarray:
    sold = history > 0
    since = np.argmax(sold[:, ::-1], axis=1).astype(np.float32)
    since[~sold.any(axis=1)] = history.shape[1]
    return since


def features_at(
    panel: Panel, origin: int, horizon: int = config.HORIZON, missed_units: float = MISSED_UNITS
) -> pd.DataFrame:
    """One row per series and target day, ordered by series and then by day."""
    history = panel.sales[:, :origin]
    # Enough days for `last_year` (371) and the pace before a run of zeros (28). Columns count from the end.
    visible = hide_empty_shelves(history[:, -399:], missed_units)
    past_price = panel.price[:, :origin]
    n = panel.n_series
    targets = np.arange(origin, origin + horizon)
    steps = np.arange(1, horizon + 1)

    with np.errstate(invalid="ignore"):
        price_mean_28 = _nanmean(past_price[:, -28:], axis=1)
        price_max = _nanmax(past_price[:, -364:])

    per_series = {
        "mean_7": _nanmean(visible[:, -7:], axis=1),
        "mean_28": _nanmean(visible[:, -28:], axis=1),
        "mean_91": _nanmean(visible[:, -91:], axis=1),
        "mean_364": _nanmean(visible[:, -364:], axis=1),
        "std_28": history[:, -28:].std(axis=1),
        "zero_share_28": (history[:, -28:] == 0).mean(axis=1),
        "days_since_sale": _days_since_last_sale(history[:, -364:]),
        "weeks_on_sale": np.isfinite(past_price).sum(axis=1) / 7,
        "store": panel.items["store_id"].astype("category").cat.codes.to_numpy(),
        "dept": panel.items["dept_id"].astype("category").cat.codes.to_numpy(),
    }
    columns = {name: np.repeat(values.astype(np.float32), horizon) for name, values in per_series.items()}

    lags = np.array([[same_weekday_lag(origin, int(h), k) for h in steps] for k in range(1, 9)])
    columns["weekday_lag_1"] = history[:, lags[0]].ravel()
    columns["weekday_lag_2"] = history[:, lags[1]].ravel()
    same_weekday = np.stack([visible[:, row - origin] for row in lags])  # (8 weeks, series, horizon)
    columns["weekday_mean_4"] = _nanmean(same_weekday[:4], axis=0).ravel()
    columns["weekday_mean_8"] = _nanmean(same_weekday, axis=0).ravel()
    # Two weeks around the same date last year, for seasonal products.
    year_ago = [_nanmean(visible[:, day - 372 : day - 357], axis=1) for day in steps]
    columns["last_year"] = np.stack(year_ago, axis=1).ravel()

    calendar = panel.calendar.iloc[targets]
    events = panel.calendar["event_type"].astype("category").cat.codes.to_numpy()
    for name, values in {
        "step": steps,
        "weekday": calendar["weekday"].to_numpy(),
        "month": calendar["month"].to_numpy(),
        "day": calendar["day"].to_numpy(),
        "event": events[targets],
        "event_tomorrow": events[np.minimum(targets + 1, len(events) - 1)],
    }.items():
        columns[name] = np.tile(values.astype(np.float32), n)
    columns["snap"] = panel.snap()[:, targets].ravel()

    price = panel.price[:, targets]
    columns["price"] = price.ravel()
    columns["price_vs_month"] = (price / price_mean_28[:, None]).ravel()
    columns["price_vs_max"] = (price / price_max[:, None]).ravel()

    return pd.DataFrame(columns, copy=False).astype(np.float32)


def training_table(
    panel: Panel,
    cutoff: int,
    weeks: int = 60,
    sample: float = 0.35,
    missed_units: float = MISSED_UNITS,
    seed: int = config.SEED,
) -> tuple[pd.DataFrame, np.ndarray]:
    """Features and targets from weekly origins before the cutoff, thinned out at random.

    Days with an empty shelf say nothing about demand, so the model does not learn from them.
    """
    rng = np.random.default_rng(seed)
    visible = hide_empty_shelves(panel.sales[:, :cutoff], missed_units)
    tables, targets = [], []
    earliest = max(cutoff - 7 * weeks, 371)  # `last_year` reads 371 days back
    for origin in range(cutoff - config.ORIGIN_STEP, earliest, -config.ORIGIN_STEP):
        horizon = min(config.HORIZON, cutoff - origin)
        y = visible[:, origin : origin + horizon].ravel()
        on_sale = np.isfinite(panel.price[:, origin : origin + horizon]).ravel()
        keep = np.flatnonzero(on_sale & np.isfinite(y) & (rng.random(len(y)) < sample))
        tables.append(features_at(panel, origin, horizon, missed_units).iloc[keep])
        targets.append(y[keep])
    return pd.concat(tables, ignore_index=True), np.concatenate(targets)


def _nanmean(values: np.ndarray, axis: int) -> np.ndarray:
    known = np.isfinite(values)
    count = known.sum(axis=axis)
    total = np.where(known, values, 0).sum(axis=axis)
    return np.where(count > 0, total / np.maximum(count, 1), np.nan).astype(np.float32)


def _nanmax(values: np.ndarray) -> np.ndarray:
    filled = np.where(np.isfinite(values), values, -np.inf).max(axis=1)
    return np.where(np.isfinite(filled), filled, np.nan).astype(np.float32)
