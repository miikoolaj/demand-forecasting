import numpy as np
import pytest

from demand_forecasting import metrics


def test_rmsse_by_hand():
    history = np.array([[0, 0, 2, 4, 2]])  # first sale on day 3, then changes +2 and -2: scale 4
    actual, forecast = np.array([[3, 3]]), np.array([[1, 3]])  # squared errors 4 and 0: mean 2
    assert metrics.rmsse(actual, forecast, history)[0] == pytest.approx(np.sqrt(2 / 4))


def test_wrmsse_uses_weights_and_skips_constant_series():
    history = np.array([[1, 3, 1], [1, 2, 1], [5, 5, 5]])
    actual = np.array([[2.0], [2.0], [9.0]])
    forecast = np.array([[0.0], [2.0], [0.0]])
    weights = np.array([0.3, 0.1, 0.6])
    assert metrics.wrmsse(actual, forecast, history, weights) == pytest.approx(0.75)


def test_wape_and_bias():
    actual, forecast = np.array([[2, 0, 2]]), np.array([[1, 1, 4]])
    assert metrics.wape(actual, forecast) == pytest.approx(1.0)
    assert metrics.bias(actual, forecast) == pytest.approx(0.5)
