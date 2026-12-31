"""MLflow runs in a local SQLite file. View them with `mlflow ui --backend-store-uri sqlite:///mlflow.db`."""

from collections.abc import Iterator
from contextlib import contextmanager

import mlflow

EXPERIMENT = "demand-forecasting"


@contextmanager
def track(name: str, params: dict) -> Iterator[None]:
    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment(EXPERIMENT)
    with mlflow.start_run(run_name=name):
        mlflow.log_params(params)
        yield


def log_scores(prefix: str, scores: dict[str, float]) -> None:
    mlflow.log_metrics({f"{prefix}_{name}": value for name, value in scores.items()})
