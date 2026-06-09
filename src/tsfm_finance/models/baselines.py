from __future__ import annotations

import numpy as np


def random_walk_forecast(context, prediction_length: int) -> np.ndarray:
    values = np.asarray(context, dtype=float).reshape(-1)
    if len(values) == 0:
        raise ValueError("context must not be empty")
    return np.repeat(values[-1], prediction_length)


def zero_forecast(prediction_length: int) -> np.ndarray:
    if prediction_length <= 0:
        raise ValueError("prediction_length must be positive")
    return np.zeros(prediction_length, dtype=float)


def historical_mean_forecast(context, prediction_length: int) -> np.ndarray:
    values = np.asarray(context, dtype=float).reshape(-1)
    if len(values) == 0:
        raise ValueError("context must not be empty")
    return np.repeat(np.mean(values), prediction_length)
