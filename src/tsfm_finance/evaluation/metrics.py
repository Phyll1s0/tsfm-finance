from __future__ import annotations

import numpy as np


def _to_1d(values) -> np.ndarray:
    arr = np.asarray(values, dtype=float)
    return arr.reshape(-1)


def mae(y_true, y_pred) -> float:
    y_true = _to_1d(y_true)
    y_pred = _to_1d(y_pred)
    return float(np.mean(np.abs(y_true - y_pred)))


def rmse(y_true, y_pred) -> float:
    y_true = _to_1d(y_true)
    y_pred = _to_1d(y_pred)
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def mase(y_true, y_pred, insample, seasonality: int = 1) -> float:
    y_true = _to_1d(y_true)
    y_pred = _to_1d(y_pred)
    insample = _to_1d(insample)
    if len(insample) <= seasonality:
        raise ValueError("insample length must be greater than seasonality")
    scale = np.mean(np.abs(insample[seasonality:] - insample[:-seasonality]))
    if scale == 0:
        return float("nan")
    return float(np.mean(np.abs(y_true - y_pred)) / scale)


def directional_accuracy(y_true_return, y_pred_return) -> float:
    y_true_return = _to_1d(y_true_return)
    y_pred_return = _to_1d(y_pred_return)
    mask = (y_true_return != 0) & (y_pred_return != 0)
    if not np.any(mask):
        return float("nan")
    return float(np.mean(np.sign(y_true_return[mask]) == np.sign(y_pred_return[mask])))
