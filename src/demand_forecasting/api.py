"""Two endpoints: a daily forecast and an order proposal."""

from typing import Annotated

from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field

from demand_forecasting import config
from demand_forecasting.service import Planner


class OrderRequest(BaseModel):
    store: str = Field(examples=["TX_1"])
    item: str = Field(examples=["FOODS_3_586"])
    on_hand: int = Field(ge=0, description="Units in the store now")
    on_the_way: int = Field(0, ge=0, description="Units ordered but not delivered yet")
    service_level: float = Field(0.95, ge=0.5, le=0.995, description="Chance that the stock lasts")


class OrderResponse(BaseModel):
    order: int
    target_level: int
    forecast: float = Field(description="Expected sales in the next 10 days")


def create_app(planner: Planner | None = None) -> FastAPI:
    plan = planner or Planner()
    app = FastAPI(title="Demand forecasting")

    def check(store: str, item: str) -> None:
        if (store, item) not in plan.row:
            raise HTTPException(404, f"Unknown product {item} in store {store}")

    @app.get("/health")
    def health() -> dict[str, str | int]:
        return {"status": "ok", **plan.info}

    @app.get("/forecast")
    def forecast(
        store: str, item: str, days: Annotated[int, Query(ge=1, le=config.HORIZON)] = 14
    ) -> dict[str, float]:
        """Expected units per day."""
        check(store, item)
        return plan.daily_forecast(store, item, days)

    @app.post("/orders")
    def order(body: OrderRequest) -> OrderResponse:
        """How many units to order today, with weekly orders and a three-day delivery."""
        check(body.store, body.item)
        proposal = plan.propose_order(
            body.store, body.item, body.on_hand, body.on_the_way, body.service_level
        )
        return OrderResponse(
            order=proposal.order, target_level=proposal.target_level, forecast=proposal.forecast
        )

    return app
