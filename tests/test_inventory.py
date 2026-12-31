import numpy as np
import pytest

from demand_forecasting.inventory import SafetyMargin, calibrate, order_up_to, simulate


def test_ten_days_by_hand():
    # Start with 10 units and sell 2 a day. On day 7 there are no units left (day 5 emptied the shelf),
    # so an order brings the level to 6. It arrives on day 10. Days 5 to 9 are lost.
    demand = np.full((1, 12), 2.0)
    outcome = simulate(demand, [np.array([10.0]), np.array([6.0])], lead_time=3)
    assert outcome.stock[0].tolist() == [8, 6, 4, 2, 0, 0, 0, 0, 0, 0, 4, 2]
    assert outcome.lost[0].tolist() == [0, 0, 0, 0, 0, 2, 2, 2, 2, 2, 0, 0]


def test_order_counts_stock_on_hand():
    demand = np.zeros((1, 14))
    outcome = simulate(demand, [np.array([5.0]), np.array([8.0])], lead_time=3)
    assert outcome.stock[0, 9] == 5
    assert outcome.stock[0, 10] == 8  # only the missing 3 units were ordered


def test_no_order_when_there_is_too_much_stock():
    outcome = simulate(np.zeros((1, 14)), [np.array([9.0]), np.array([4.0])], lead_time=3)
    assert outcome.stock[0, -1] == 9


def test_units_are_conserved():
    rng = np.random.default_rng(1)
    demand = rng.poisson(3, (50, 28)).astype(float)
    levels = [rng.integers(10, 40, 50).astype(float) for _ in range(4)]
    outcome = simulate(demand, levels)
    assert np.allclose(outcome.sold + outcome.lost, demand)
    assert (outcome.stock >= 0).all()


@pytest.mark.parametrize("service_level", [0.8, 0.95])
def test_margin_reaches_the_requested_probability(service_level):
    rng = np.random.default_rng(2)
    mean = rng.gamma(3.0, 20.0, 40_000)  # large enough for rounding to whole units not to matter
    demand = rng.poisson(mean * rng.gamma(4.0, 0.25, len(mean)))  # skewed, not normal
    spread = mean / 2
    margin = SafetyMargin(mean[:20_000], demand[:20_000], spread[:20_000])
    level = order_up_to(mean[20_000:], spread[20_000:], margin.factor(service_level))
    covered = demand[20_000:] <= level
    assert covered.mean() == pytest.approx(service_level, abs=0.02)


def test_margin_is_learned_only_from_finished_windows(panel):
    """An origin nine days before the start still has a day inside the period, so it must not count."""
    forecasts = {o: np.ones((panel.n_series, 28)) for o in (400, 490, 491)}
    margin = calibrate(panel, forecasts, before=500)
    assert len(margin.errors) == 2 * panel.n_series
