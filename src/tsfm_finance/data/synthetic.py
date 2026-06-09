from __future__ import annotations

import numpy as np
import pandas as pd


def make_synthetic_series(
    n: int = 320,
    seed: int = 7,
    trend: float = 0.025,
    seasonal_period: int = 30,
    noise_scale: float = 0.35,
) -> pd.Series:
    """Create a simple positive univariate series for smoke tests."""
    rng = np.random.default_rng(seed)
    t = np.arange(n, dtype=float)
    seasonal = 2.0 * np.sin(2.0 * np.pi * t / seasonal_period)
    drift = trend * t
    noise = rng.normal(0.0, noise_scale, size=n).cumsum() * 0.08
    values = 50.0 + drift + seasonal + noise
    index = pd.date_range("2020-01-01", periods=n, freq="D")
    return pd.Series(values, index=index, name="synthetic")
