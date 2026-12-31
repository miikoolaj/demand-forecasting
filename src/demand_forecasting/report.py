"""Every number and figure of the README, computed from the stored forecasts."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.dates import DateFormatter, WeekdayLocator

from demand_forecasting import backtest, config, evaluate
from demand_forecasting.data import Panel

LABELS = {
    "seasonal_naive": "Last week repeated",
    "weekday_average": "Four-week average",
    "smoothing": "Exponential smoothing",
    "lightgbm": "LightGBM",
    "lightgbm_raw": "LightGBM, empty shelves left in",
    "lstm": "LSTM",
    "conv": "Conv1D",
    "chronos": "Chronos-3 (not trained here)",
    "average": "Average of LightGBM, LSTM and Chronos-3",
}
BLENDED = ("lightgbm", "lstm", "chronos")
REFERENCE = "smoothing"  # the best simple method on the validation windows
PAIRS = (
    ("chronos", "lightgbm"),
    ("chronos", "average"),
    ("chronos", "weekday_average"),
    ("chronos", "seasonal_naive"),
    ("lstm", "lightgbm"),
    ("lightgbm", "lightgbm_raw"),
)
FILL_RATES = (0.90, 0.95, 0.97)

INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
COLORS = {"smoothing": "#257de0", "lightgbm": "#f47230", "chronos": "#00b894"}


def build(panel: Panel, forecast_dir: Path) -> dict:
    forecasts = {name: backtest.load(name, forecast_dir) for name in LABELS if name != "average"}
    forecasts["average"] = {
        origin: np.mean([forecasts[name][origin] for name in BLENDED], axis=0)
        for origin in forecasts["lightgbm"]
    }
    frontiers = {name: evaluate.frontier(panel, f) for name, f in forecasts.items()}
    reference = frontiers[REFERENCE]
    textbook = evaluate.frontier(panel, forecasts[REFERENCE], textbook=True)

    results: dict = {
        "accuracy": {
            name: {
                "validation": backtest.accuracy(panel, f, config.VALIDATION_CUTOFFS),
                "test": backtest.accuracy(panel, f, config.TEST_CUTOFFS),
            }
            for name, f in forecasts.items()
        },
        "stock": {
            name: {str(rate): _stock_row(f, reference, rate) for rate in FILL_RATES}
            for name, f in frontiers.items()
        },
        "pairs": {f"{a} vs {b}": _stock_row(frontiers[a], frontiers[b], 0.95) for a, b in PAIRS},
        "own margin vs textbook": {
            "textbook_stock_value": textbook.stock_at(0.95),
            **_stock_row(reference, textbook, 0.95),
        },
        "by_month": _by_month(panel, forecasts),
        "by_store": _by_store(panel, forecasts),
        "test_period": {
            "days": panel.n_days - config.TEST_CUTOFFS[0],
            "units_sold": float(panel.sales[:, config.TEST_CUTOFFS[0] :].sum()),
        },
    }
    config.RESULTS_DIR.mkdir(exist_ok=True)
    (config.RESULTS_DIR / "results.json").write_text(json.dumps(_rounded(results), indent=2) + "\n")

    config.FIGURES_DIR.mkdir(exist_ok=True)
    plot_frontier(frontiers)
    plot_stock_change(results["stock"])
    plot_empty_shelf(panel, forecasts["lightgbm_raw"], forecasts["lightgbm"])
    return results


def _stock_row(model: evaluate.Frontier, reference: evaluate.Frontier, rate: float) -> dict:
    change, low, high = evaluate.stock_change(model, reference, rate)
    return {"stock_value": model.stock_at(rate), "change": change, "low": low, "high": high}


def _by_month(panel: Panel, forecasts: dict[str, dict[int, np.ndarray]]) -> dict:
    """The same comparison in four separate windows. The first two were also used to choose settings."""
    result = {}
    for start in (*config.VALIDATION_CUTOFFS[1:], *config.TEST_CUTOFFS):
        period = (start, start + config.HORIZON)
        reference = evaluate.frontier(panel, forecasts[REFERENCE], period)
        first_day = str(panel.calendar["date"].iloc[start].date())
        result[first_day] = {
            name: _stock_row(evaluate.frontier(panel, forecasts[name], period), reference, 0.95)
            for name in ("lightgbm", "lstm", "chronos")
        }
    return result


def _by_store(panel: Panel, forecasts: dict[str, dict[int, np.ndarray]]) -> dict:
    result = {}
    for store in config.STORES:
        rows = (panel.items["store_id"] == store).to_numpy()
        part = panel.store(store)
        own = {
            name: evaluate.frontier(part, {origin: f[rows] for origin, f in forecasts[name].items()})
            for name in (REFERENCE, "lightgbm", "chronos")
        }
        result[store] = {n: _stock_row(own[n], own[REFERENCE], 0.95) for n in ("lightgbm", "chronos")}
    return result


def _rounded(value):
    if isinstance(value, dict):
        return {k: _rounded(v) for k, v in value.items()}
    return round(value, 4) if isinstance(value, float) else value


def _axes(width: float, height: float):
    figure, axes = plt.subplots(figsize=(width, height), dpi=160, layout="constrained")
    _style(axes)
    return figure, axes


def _style(axes) -> None:
    axes.spines[["top", "right", "left"]].set_visible(False)
    axes.spines["bottom"].set_color(GRID)
    axes.tick_params(colors=MUTED, length=0, labelsize=9)
    axes.set_axisbelow(True)


def plot_frontier(frontiers: dict[str, evaluate.Frontier]) -> None:
    """Stock against availability: the lower the line, the less money on the shelf."""
    figure, axes = _axes(7.5, 4.2)
    for name, color in COLORS.items():
        served, stock = frontiers[name].curve()
        shown = (served >= 0.88) & (served <= 0.99)
        axes.plot(
            served[shown] * 100, stock[shown] / 1000, color=color, lw=2, marker="o", ms=5, label=LABELS[name]
        )
    axes.grid(axis="y", color=GRID, lw=0.8)
    axes.set_xlabel("Demand served from stock (%)", color=MUTED, fontsize=9)
    axes.set_ylabel("Average stock (thousand $)", color=MUTED, fontsize=9)
    axes.legend(frameon=False, fontsize=9, labelcolor=INK, loc="upper left")
    axes.set_title("Stock needed for each level of availability", loc="left", fontsize=11, color=INK)
    figure.savefig(config.FIGURES_DIR / "stock_vs_availability.png")
    plt.close(figure)


def plot_stock_change(stock: dict, rate: float = 0.95) -> None:
    """Difference in stock against exponential smoothing, with bootstrap intervals."""
    names = [n for n in LABELS if n not in (REFERENCE, "seasonal_naive")]
    names.sort(key=lambda n: stock[n][str(rate)]["change"], reverse=True)
    figure, axes = _axes(7.5, 2.9)
    for y, name in enumerate(names):
        row = stock[name][str(rate)]
        axes.plot(
            [row["low"] * 100, row["high"] * 100], [y, y], color="#84b9f3", lw=6, solid_capstyle="round"
        )
        axes.plot(row["change"] * 100, y, "o", color="#257de0", ms=8, mec="white", mew=1.5)
        label = f"{row['change']:+.1%}".replace("-", "\u2212")
        axes.annotate(
            label, (row["change"] * 100, y), (0, 9), textcoords="offset points",
            ha="center", fontsize=9, color=INK,
        )  # fmt: skip
    axes.axvline(0, color=MUTED, lw=1)
    axes.set_yticks(range(len(names)), [LABELS[n] for n in names], color=INK, fontsize=9)
    axes.set_ylim(-0.5, len(names) - 0.2)
    axes.set_xlabel("Stock compared with exponential smoothing (%)", color=MUTED, fontsize=9)
    axes.set_title(f"Stock needed to serve {rate:.0%} of demand", loc="left", fontsize=11, color=INK)
    figure.savefig(config.FIGURES_DIR / "stock_change.png")
    plt.close(figure)


def plot_empty_shelf(panel: Panel, raw: dict[int, np.ndarray], hidden: dict[int, np.ndarray]) -> None:
    """The best-selling product of the first store: a gap in sales, and forecasts made a year later."""
    cutoff = config.TEST_CUTOFFS[-1]
    first_store = panel.items["store_id"] == panel.items["store_id"].iloc[0]
    totals = np.where(first_store, panel.sales[:, cutoff - 28 : cutoff].sum(axis=1), 0)
    row = int(totals.argmax())
    days = panel.calendar["date"].to_numpy()
    figure, (year_ago, now) = plt.subplots(
        1, 2, figsize=(9.5, 3.4), dpi=160, layout="constrained", sharey=True, width_ratios=(1, 1.15)
    )
    past = slice(cutoff - 380, cutoff - 310)
    year_ago.plot(days[past], panel.sales[row, past], color=MUTED, lw=1.5)
    recent = slice(cutoff - 42, panel.n_days)
    ahead = days[cutoff : cutoff + config.HORIZON]
    now.plot(days[recent], panel.sales[row, recent], color=MUTED, lw=1.5, label="Sales")
    now.plot(ahead, raw[cutoff][row], color="#f9b898", lw=2, label="LightGBM, empty shelves left in")
    now.plot(
        ahead, hidden[cutoff][row], color=COLORS["lightgbm"], lw=2, label="LightGBM, empty shelves hidden"
    )
    now.axvline(days[cutoff], color=GRID, lw=1.5)
    item, store = panel.items.loc[row, ["item_id", "store_id"]]
    for axes, title in (
        (year_ago, f"{item} in store {store}, a year earlier"),
        (now, "Forecast for 28 days"),
    ):
        _style(axes)
        axes.grid(axis="y", color=GRID, lw=0.8)
        axes.xaxis.set_major_formatter(DateFormatter("%d %b"))
        axes.xaxis.set_major_locator(WeekdayLocator(byweekday=0, interval=2))
        axes.set_title(title, loc="left", fontsize=10.5, color=INK)
    year_ago.set_ylabel("Units per day", color=MUTED, fontsize=9)
    now.set_ylim(0, 1.45 * panel.sales[row, recent].max())
    now.legend(frameon=False, fontsize=8.5, labelcolor=INK, loc="upper left")
    figure.savefig(config.FIGURES_DIR / "empty_shelf.png")
    plt.close(figure)
