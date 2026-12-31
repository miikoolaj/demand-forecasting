import pytest
from fastapi.testclient import TestClient

from demand_forecasting import plan
from demand_forecasting.api import create_app
from demand_forecasting.models.baselines import ExponentialSmoothing
from demand_forecasting.service import Planner


@pytest.fixture(scope="module")
def client(panel, tmp_path_factory):
    folder = tmp_path_factory.mktemp("plan")
    plan.make(ExponentialSmoothing(), panel, folder)
    return TestClient(create_app(Planner(folder)))


ORDER = {"store": "CA_1", "item": "FOODS_1_000", "on_hand": 3, "on_the_way": 2}


def test_forecast_starts_the_day_after_the_data(client, panel):
    answer = client.get("/forecast", params={"store": "TX_1", "item": "FOODS_2_001", "days": 10}).json()
    assert len(answer) == 10
    assert next(iter(answer)) == str(panel.calendar["date"][panel.n_days].date())
    expected = ExponentialSmoothing().predict(panel, panel.n_days)[13]  # second product of the second store
    assert list(answer.values()) == pytest.approx(expected[:10].tolist(), abs=0.01)


def test_order_covers_the_gap_to_the_target_level(client):
    answer = client.post("/orders", json=ORDER).json()
    assert answer["order"] == max(answer["target_level"] - 5, 0)
    assert answer["target_level"] >= answer["forecast"]


def test_higher_service_level_never_orders_less(client):
    levels = [client.post("/orders", json=ORDER | {"service_level": s}).json() for s in (0.6, 0.9, 0.99)]
    targets = [level["target_level"] for level in levels]
    assert targets == sorted(targets)


def test_full_store_orders_nothing(client):
    assert client.post("/orders", json=ORDER | {"on_hand": 10_000}).json()["order"] == 0


def test_unknown_product_and_bad_input(client):
    assert client.post("/orders", json=ORDER | {"item": "NOPE"}).status_code == 404
    assert client.post("/orders", json=ORDER | {"on_hand": -1}).status_code == 422
