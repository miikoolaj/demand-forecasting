import numpy as np
import pytest

from demand_forecasting.data import Panel
from demand_forecasting.features import features_at, hide_empty_shelves, same_weekday_lag, training_table

ORIGIN = 500


@pytest.mark.parametrize("step", [1, 6, 7, 8, 14, 15, 28])
def test_weekday_lag_is_the_latest_known_day_with_the_same_weekday(step):
    target = ORIGIN + step - 1
    lag = same_weekday_lag(ORIGIN, step)
    assert (target - lag) % 7 == 0
    assert ORIGIN - 7 <= lag < ORIGIN


def test_features_ignore_sales_after_the_origin(panel):
    changed = Panel(panel.items, panel.sales.copy(), panel.price, panel.calendar)
    changed.sales[:, ORIGIN:] = 999
    assert features_at(panel, ORIGIN).equals(features_at(changed, ORIGIN))


def test_row_order_and_values(panel):
    table = features_at(panel, ORIGIN)
    assert len(table) == panel.n_series * 28
    row = table.iloc[3 * 28 + 9]  # series 3, step 10
    assert row["step"] == 10
    assert row["mean_7"] == pytest.approx(panel.sales[3, ORIGIN - 7 : ORIGIN].mean())
    assert row["weekday_lag_1"] == panel.sales[3, ORIGIN + 9 - 14]
    assert row["weekday"] == panel.calendar["weekday"][ORIGIN + 9]


def test_days_since_last_sale(panel):
    quiet = Panel(panel.items, panel.sales.copy(), panel.price, panel.calendar)
    quiet.sales[0, ORIGIN - 5 : ORIGIN] = 0
    quiet.sales[0, ORIGIN - 6] = 2
    quiet.sales[1, :ORIGIN] = 0
    since = features_at(quiet, ORIGIN)["days_since_sale"].to_numpy().reshape(-1, 28)[:, 0]
    assert since[0] == 5
    assert since[1] == 364


def test_long_runs_of_zeros_are_hidden_only_in_selling_products():
    sales = np.ones((3, 100), dtype=np.float32) * [[2], [0.5], [2]]
    sales[0, 40:50] = 0  # 20 units missing: an empty shelf
    sales[1, 40:50] = 0  # 5 units missing: may be chance
    sales[2, 80:90] = 0  # only ten days of sales since then: too early to tell
    hidden = np.isnan(hide_empty_shelves(sales))
    assert np.flatnonzero(hidden[0]).tolist() == list(range(40, 50))
    assert not hidden[1:].any()


def test_empty_shelf_a_year_ago_does_not_lower_the_yearly_feature(panel):
    sold_out = Panel(panel.items, np.full_like(panel.sales, 3), panel.price, panel.calendar)
    sold_out.sales[0, ORIGIN - 375 + 5 : ORIGIN - 340] = 0
    table = features_at(sold_out, ORIGIN)
    last_year = table["last_year"].to_numpy().reshape(-1, 28)
    assert np.nanmin(last_year) == pytest.approx(3)


def test_training_targets_end_before_the_cutoff(panel):
    changed = Panel(panel.items, panel.sales.copy(), panel.price, panel.calendar)
    changed.sales[:, 600:] = 999
    table, target = training_table(changed, 600, weeks=20, sample=1.0)
    assert len(table) == len(target)
    assert target.max() < 999
    assert table.to_numpy()[:, :5].max() < 999
