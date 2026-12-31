"""One LightGBM model for all products and all 28 days ahead."""

import lightgbm as lgb
import numpy as np

from demand_forecasting import config
from demand_forecasting.data import Panel
from demand_forecasting.features import CATEGORICAL, MISSED_UNITS, features_at, training_table

# Tweedie suits sales: many exact zeros and a long right tail, and it predicts the mean.
PARAMS = {
    "objective": "tweedie",
    "tweedie_variance_power": 1.1,
    "learning_rate": 0.05,
    "num_leaves": 127,
    "min_data_in_leaf": 200,
    "feature_fraction": 0.7,
    "bagging_fraction": 0.7,
    "bagging_freq": 1,
    "lambda_l2": 1.0,
    "max_cat_to_onehot": 8,
    "verbosity": -1,
    "seed": config.SEED,
    "num_threads": 8,
}
ROUNDS = 400


class LightGBMForecaster:
    def __init__(
        self,
        params: dict | None = None,
        rounds: int = ROUNDS,
        sample: float = 0.35,
        missed_units: float = MISSED_UNITS,
        name: str = "lightgbm",
    ):
        self.name = name
        self.params = {**PARAMS, **(params or {})}
        self.rounds = rounds
        self.sample = sample
        self.missed_units = missed_units
        self.booster: lgb.Booster | None = None

    def fit(self, panel: Panel, cutoff: int) -> None:
        table, target = training_table(panel, cutoff, sample=self.sample, missed_units=self.missed_units)
        dataset = lgb.Dataset(table, target, categorical_feature=CATEGORICAL, free_raw_data=True)
        self.booster = lgb.train(self.params, dataset, num_boost_round=self.rounds)

    def predict(self, panel: Panel, origin: int) -> np.ndarray:
        if self.booster is None:
            raise RuntimeError("Fit the model first")
        predicted = np.asarray(
            self.booster.predict(features_at(panel, origin, missed_units=self.missed_units))
        )
        return predicted.reshape(panel.n_series, config.HORIZON).astype(np.float32)
