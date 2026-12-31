"""Chronos-3, a pretrained time-series model, used without any training on this data."""

import numpy as np
import torch

from demand_forecasting import config
from demand_forecasting.data import Panel

MODEL_ID = "amazon/chronos-3-small"  # 156M parameters, Apache 2.0
CONTEXT = 512
# Middles of 50 equal slices of probability. Their average approximates the mean of the forecast.
LEVELS = [round(0.01 + 0.02 * i, 2) for i in range(50)]


class ChronosForecaster:
    name = "chronos"

    def __init__(self, model_id: str = MODEL_ID, batch: int = 512, device: str | None = None):
        from chronos import Chronos3Pipeline

        self.params = {"model": model_id, "context_days": CONTEXT, "quantiles": len(LEVELS)}
        self.batch = batch
        device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.pipeline = Chronos3Pipeline.from_pretrained(model_id, device_map=device)

    def fit(self, panel: Panel, cutoff: int) -> None:
        pass

    def predict(self, panel: Panel, origin: int) -> np.ndarray:
        """Mean forecast.

        The model returns quantiles. The median is the usual point forecast, but here it is often 0:
        a product sold on 4 days out of 10 has median 0 and still needs stock. Hence the mean.
        """
        history = panel.sales[:, max(0, origin - CONTEXT) : origin]
        quantiles, _ = self.pipeline.predict_quantiles(
            list(history),
            prediction_length=config.HORIZON,
            quantile_levels=LEVELS,
            batch_size=self.batch,
            cross_learning=False,  # a forecast must not depend on which products share its batch
            snap_integers=False,
        )
        return torch.stack([q[0] for q in quantiles]).mean(dim=2).cpu().numpy().astype(np.float32)
