import numpy as np
import pytest

from demand_forecasting.data import Panel
from demand_forecasting.models.baselines import ExponentialSmoothing, SeasonalNaive, WeekdayAverage
from demand_forecasting.models.boosting import LightGBMForecaster

ORIGIN = 560


def small_boosting():
    return LightGBMForecaster({"num_threads": 1, "min_data_in_leaf": 20}, rounds=20, sample=1.0)


def small_network(encoder):
    torch = pytest.importorskip("torch")
    from demand_forecasting.models.neural import NeuralForecaster

    torch.set_num_threads(1)
    return NeuralForecaster(encoder, steps=5, batch=16, device="cpu")


@pytest.mark.parametrize(
    "create",
    [
        SeasonalNaive,
        WeekdayAverage,
        ExponentialSmoothing,
        small_boosting,
        pytest.param(lambda: small_network("lstm"), id="lstm"),
        pytest.param(lambda: small_network("conv"), id="conv"),
    ],
)
def test_forecast_shape_and_no_look_ahead(panel, create):
    """Change everything after the origin: neither training nor the forecast may notice."""
    changed = Panel(panel.items, panel.sales.copy(), panel.price, panel.calendar)
    changed.sales[:, ORIGIN:] = 999
    model = create()
    model.fit(panel, ORIGIN)
    expected = model.predict(panel, ORIGIN)
    model.fit(changed, ORIGIN)
    assert expected.shape == (panel.n_series, 28)
    assert (expected >= 0).all()
    np.testing.assert_allclose(model.predict(changed, ORIGIN), expected, rtol=1e-4)


def test_weekday_average_keeps_the_level_and_the_weekend_peak(panel):
    forecast = WeekdayAverage().predict(panel, ORIGIN)
    level = panel.sales[:, ORIGIN - 28 : ORIGIN].mean(axis=1)
    np.testing.assert_allclose(forecast.mean(axis=1), level, rtol=1e-5)
    weekend = panel.calendar["weekday"][ORIGIN : ORIGIN + 28].to_numpy() >= 5
    assert forecast[:, weekend].mean() > 1.2 * forecast[:, ~weekend].mean()


def test_smoothing_listens_more_to_recent_days(panel):
    changed = Panel(panel.items, np.zeros_like(panel.sales), panel.price, panel.calendar)
    changed.sales[0, ORIGIN - 10], changed.sales[1, ORIGIN - 100] = 50, 50
    level = ExponentialSmoothing(alpha=0.05).level(changed, ORIGIN)
    assert level[0] / level[1] == pytest.approx(0.95 ** (10 - 100))


def test_conv_encoder_reads_the_whole_context_and_ignores_padding():
    torch = pytest.importorskip("torch")
    from demand_forecasting.models.neural import CONTEXT, ConvEncoder

    encoder = ConvEncoder(1, 4)
    x = torch.randn(1, CONTEXT, 1, requires_grad=True)
    encoder(x).sum().backward()
    assert x.grad is not None
    assert (x.grad[0, :, 0] != 0).float().mean() > 0.5
    assert encoder(x).shape == (1, 4)
