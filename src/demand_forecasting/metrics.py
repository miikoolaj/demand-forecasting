"""Forecast accuracy. All functions take arrays of shape (series, days)."""

import numpy as np


def rmsse(actual: np.ndarray, forecast: np.ndarray, history: np.ndarray) -> np.ndarray:
    """Error of each series relative to a naive "same as yesterday" forecast on its history.

    As in the M5 competition, days before the first sale are left out of the scale.
    """
    started = np.cumsum(history > 0, axis=1) > 0
    change = np.diff(history, axis=1) ** 2
    valid = started[:, :-1]
    scale = (change * valid).sum(axis=1) / np.maximum(valid.sum(axis=1), 1)
    mse = ((actual - forecast) ** 2).mean(axis=1)
    return np.sqrt(mse / np.where(scale > 0, scale, np.nan))


def wrmsse(actual: np.ndarray, forecast: np.ndarray, history: np.ndarray, weights: np.ndarray) -> float:
    """RMSSE averaged with revenue weights: an error on a product that earns more counts more."""
    errors = rmsse(actual, forecast, history)
    known = np.isfinite(errors)
    return float((errors[known] * weights[known]).sum() / weights[known].sum())


def wape(actual: np.ndarray, forecast: np.ndarray) -> float:
    """Sum of absolute errors divided by the sum of sales."""
    return float(np.abs(actual - forecast).sum() / actual.sum())


def bias(actual: np.ndarray, forecast: np.ndarray) -> float:
    """Above zero: the model forecasts too much."""
    return float((forecast.sum() - actual.sum()) / actual.sum())
