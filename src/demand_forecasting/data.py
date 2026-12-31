"""Download M5 and turn it into plain arrays: one row per product and store, one column per day."""

import hashlib
import shutil
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from demand_forecasting import config

ID_COLUMNS = ["item_id", "dept_id", "cat_id", "store_id", "state_id"]


@dataclass
class Panel:
    """Sales, prices and calendar on a common day axis. Column 0 is day d_1.

    Prices and the calendar run 28 days longer than sales: a store plans both in advance.
    """

    items: pd.DataFrame  # ID_COLUMNS, one row per series
    sales: np.ndarray  # (series, days) float32
    price: np.ndarray  # (series, days + 28) float32, NaN while the product is not on sale
    calendar: pd.DataFrame  # one row per day: date, weekday, month, event_type, snap_<state>

    @property
    def n_series(self) -> int:
        return len(self.items)

    @property
    def n_days(self) -> int:
        return self.sales.shape[1]

    def snap(self) -> np.ndarray:
        """Days on which food benefits are paid out in the state of each series: (series, days)."""
        by_state = {s: self.calendar[f"snap_{s}"].to_numpy() for s in self.items["state_id"].unique()}
        return np.stack([by_state[s] for s in self.items["state_id"]]).astype(np.float32)

    def store(self, name: str) -> "Panel":
        """The same panel cut down to one store."""
        rows = (self.items["store_id"] == name).to_numpy()
        return Panel(
            self.items[rows].reset_index(drop=True), self.sales[rows], self.price[rows], self.calendar
        )

    def revenue_weights(self, cutoff: int, days: int = 28) -> np.ndarray:
        """Share of each series in the revenue of the last `days` days before the cutoff."""
        window = slice(cutoff - days, cutoff)
        revenue = np.nansum(self.sales[:, window] * self.price[:, window], axis=1)
        return revenue / revenue.sum()


def download(data_dir: Path = config.DATA_DIR) -> Path:
    """Fetch the archive (48 MB) from Zenodo, check its MD5 and unpack it."""
    raw = data_dir / "raw"
    if (raw / "sales_train_evaluation.csv").exists():
        return raw
    raw.mkdir(parents=True, exist_ok=True)
    archive = data_dir / "m5.zip"
    with urllib.request.urlopen(config.M5_URL, timeout=60) as response, archive.open("wb") as target:
        shutil.copyfileobj(response, target)
    digest = hashlib.md5(archive.read_bytes()).hexdigest()
    if digest != config.M5_MD5:
        archive.unlink()
        raise RuntimeError(f"M5 archive has MD5 {digest}, expected {config.M5_MD5}")
    with zipfile.ZipFile(archive) as z:
        for name in ("calendar.csv", "sales_train_evaluation.csv", "sell_prices.csv"):
            z.extract(name, raw)
    archive.unlink()
    return raw


def build_panel(raw: Path, stores: tuple[str, ...] = config.STORES) -> Panel:
    sales = pd.read_csv(raw / "sales_train_evaluation.csv")
    sales = sales[sales["store_id"].isin(stores)].reset_index(drop=True)
    day_columns = [c for c in sales.columns if c.startswith("d_")]

    calendar = pd.read_csv(raw / "calendar.csv", parse_dates=["date"])
    prices = pd.read_csv(raw / "sell_prices.csv")
    prices = prices[prices["store_id"].isin(stores)]
    weekly = prices.pivot(index=["store_id", "item_id"], columns="wm_yr_wk", values="sell_price")
    weekly = weekly.reindex(pd.MultiIndex.from_frame(sales[["store_id", "item_id"]]))
    daily_price = weekly.reindex(columns=calendar["wm_yr_wk"]).to_numpy(dtype=np.float32)

    calendar = pd.DataFrame(
        {
            "date": calendar["date"],
            "weekday": calendar["date"].dt.day_of_week,  # Monday = 0
            "month": calendar["month"],
            "day": calendar["date"].dt.day,
            "event_type": calendar["event_type_1"].fillna("none"),
            **{f"snap_{s}": calendar[f"snap_{s}"] for s in ("CA", "TX", "WI")},
        }
    )
    return Panel(
        items=sales[ID_COLUMNS],
        sales=sales[day_columns].to_numpy(dtype=np.float32),
        price=daily_price,
        calendar=calendar,
    )


def save_panel(panel: Panel, data_dir: Path = config.DATA_DIR) -> None:
    panel.items.to_parquet(data_dir / "items.parquet")
    panel.calendar.to_parquet(data_dir / "calendar.parquet")
    np.savez_compressed(data_dir / "panel.npz", sales=panel.sales, price=panel.price)


def load_panel(data_dir: Path = config.DATA_DIR) -> Panel:
    if not (data_dir / "panel.npz").exists():
        raise FileNotFoundError(f"No prepared data in {data_dir}/. Run `demand data` first.")
    arrays = np.load(data_dir / "panel.npz")
    return Panel(
        items=pd.read_parquet(data_dir / "items.parquet"),
        sales=arrays["sales"],
        price=arrays["price"],
        calendar=pd.read_parquet(data_dir / "calendar.parquet"),
    )
