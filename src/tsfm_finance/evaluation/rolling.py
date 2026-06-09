from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class RollingWindow:
    window_id: int
    context: pd.Series
    truth: pd.Series


def iter_rolling_windows(
    series: pd.Series,
    context_length: int,
    prediction_length: int,
    step: int,
    max_windows: int | None = None,
) -> Iterator[RollingWindow]:
    """Yield fixed-size rolling-origin windows from a univariate series."""
    if context_length <= 0:
        raise ValueError("context_length must be positive")
    if prediction_length <= 0:
        raise ValueError("prediction_length must be positive")
    if step <= 0:
        raise ValueError("step must be positive")

    clean = series.dropna()
    last_start = len(clean) - context_length - prediction_length
    if last_start < 0:
        raise ValueError("series is too short for the requested rolling setup")

    count = 0
    for start in range(0, last_start + 1, step):
        if max_windows is not None and count >= max_windows:
            break
        context = clean.iloc[start : start + context_length]
        truth = clean.iloc[start + context_length : start + context_length + prediction_length]
        yield RollingWindow(window_id=count, context=context, truth=truth)
        count += 1
