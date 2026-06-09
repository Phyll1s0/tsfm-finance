from __future__ import annotations

from collections.abc import Iterable

import numpy as np
import pandas as pd


PRICE_COLUMNS = ["open", "high", "low", "close"]
CHINA_AI_TECH_SYMBOLS = {
    "002230.SZ",
    "688256.SS",
    "300308.SZ",
    "300502.SZ",
    "300394.SZ",
    "000977.SZ",
    "601138.SS",
    "688041.SS",
    "688981.SS",
    "688111.SS",
    "002415.SZ",
    "300496.SZ",
    "603019.SS",
    "688008.SS",
    "688012.SS",
    "002049.SZ",
    "002371.SZ",
    "300782.SZ",
    "688126.SS",
    "688396.SS",
    "300033.SZ",
    "300418.SZ",
    "300624.SZ",
    "002236.SZ",
}


def _infer_market_region(symbol: str) -> str:
    if symbol.endswith((".SS", ".SZ", ".BJ")):
        return "china_equity"
    if symbol.endswith("-USD"):
        return "crypto"
    return "us_equity"


def _infer_theme_group(symbol: str) -> str:
    if symbol in CHINA_AI_TECH_SYMBOLS:
        return "china_ai_tech"
    region = _infer_market_region(symbol)
    if region == "china_equity":
        return "china_broad"
    if region == "us_equity":
        return "us_large_cap"
    return region


def _safe_log_ratio(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
    numerator = pd.to_numeric(numerator, errors="coerce")
    denominator = pd.to_numeric(denominator, errors="coerce")
    ratio = numerator / denominator
    ratio = ratio.where((numerator > 0) & (denominator > 0) & np.isfinite(ratio))
    return np.log(ratio)


def _safe_ratio(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
    numerator = pd.to_numeric(numerator, errors="coerce")
    denominator = pd.to_numeric(denominator, errors="coerce")
    ratio = numerator / denominator
    return ratio.where((denominator != 0) & np.isfinite(ratio))


def _rolling_zscore(values: pd.Series, window: int, min_periods: int | None = None) -> pd.Series:
    rolling = values.rolling(window=window, min_periods=min_periods or window)
    std = rolling.std(ddof=0).replace(0, np.nan)
    return (values - rolling.mean()) / std


def _ternary_regime(values: pd.Series, low: float = -0.5, high: float = 0.5) -> pd.Series:
    regime = pd.Series(
        np.select([values < low, values > high], [-1.0, 1.0], default=0.0),
        index=values.index,
        dtype=float,
    )
    return regime.where(values.notna())


def _shock_regime(values: pd.Series, high: float = 1.0, extreme: float = 2.0) -> pd.Series:
    abs_values = values.abs()
    regime = pd.Series(
        np.select([abs_values >= extreme, abs_values >= high], [2.0, 1.0], default=0.0),
        index=values.index,
        dtype=float,
    )
    return regime.where(values.notna())


def _forward_realized_volatility(returns: pd.Series, horizon: int) -> pd.Series:
    squared = returns.pow(2).to_numpy(dtype=float)
    out = np.full(len(squared), np.nan, dtype=float)
    for idx in range(len(squared) - horizon):
        window = squared[idx + 1 : idx + horizon + 1]
        if not np.isnan(window).any():
            out[idx] = float(np.sqrt(window.sum()))
    return pd.Series(out, index=returns.index)


def _add_symbol_features(frame: pd.DataFrame, horizons: Iterable[int]) -> pd.DataFrame:
    data = frame.sort_values("date").copy()
    data["prev_close"] = data["close"].shift(1)
    data["log_close"] = np.log(data["close"])
    data["log_return"] = data["log_close"].diff()
    data["log_open_to_prev_close"] = _safe_log_ratio(data["open"], data["prev_close"])
    data["log_high_to_prev_close"] = _safe_log_ratio(data["high"], data["prev_close"])
    data["log_low_to_prev_close"] = _safe_log_ratio(data["low"], data["prev_close"])
    data["candle_body"] = _safe_log_ratio(data["close"], data["open"])
    data["candle_range"] = _safe_log_ratio(data["high"], data["low"])
    data["upper_shadow"] = _safe_log_ratio(data["high"], data[["open", "close"]].max(axis=1))
    data["lower_shadow"] = _safe_log_ratio(data[["open", "close"]].min(axis=1), data["low"])
    data["log_volume"] = np.log1p(pd.to_numeric(data["volume"], errors="coerce").clip(lower=0))

    raw_range = (data["high"] - data["low"]).replace(0, np.nan)
    body_abs = (data["close"] - data["open"]).abs()
    upper_raw = data["high"] - data[["open", "close"]].max(axis=1)
    lower_raw = data[["open", "close"]].min(axis=1) - data["low"]
    true_range = pd.concat(
        [
            data["high"] - data["low"],
            (data["high"] - data["prev_close"]).abs(),
            (data["low"] - data["prev_close"]).abs(),
        ],
        axis=1,
    ).max(axis=1)

    data["kline_close_location"] = _safe_ratio(data["close"] - data["low"], raw_range) - 0.5
    data["kline_body_to_range"] = _safe_ratio(body_abs, raw_range)
    data["kline_upper_shadow_to_range"] = _safe_ratio(upper_raw.clip(lower=0), raw_range)
    data["kline_lower_shadow_to_range"] = _safe_ratio(lower_raw.clip(lower=0), raw_range)
    data["kline_shadow_balance"] = data["kline_lower_shadow_to_range"] - data["kline_upper_shadow_to_range"]
    data["kline_true_range_pct"] = _safe_ratio(true_range, data["prev_close"])
    data["kline_gap_abs"] = data["log_open_to_prev_close"].abs()
    data["kline_return_abs"] = data["log_return"].abs()
    data["kline_body_direction"] = np.sign(data["candle_body"]).astype(float)
    data["kline_return_direction"] = np.sign(data["log_return"]).astype(float)
    data["kline_gap_direction"] = np.sign(data["log_open_to_prev_close"]).astype(float)
    data["kline_reversal_pressure"] = data["kline_shadow_balance"] * data["kline_body_direction"]

    for window in (5, 10, 20):
        rolling_return = data["log_return"].rolling(window=window, min_periods=window)
        data[f"return_mean_{window}"] = rolling_return.mean()
        data[f"return_std_{window}"] = rolling_return.std(ddof=0)
        data[f"realized_vol_{window}"] = np.sqrt(data["log_return"].pow(2).rolling(window, min_periods=window).sum())

    rolling_volume = data["log_volume"].rolling(window=20, min_periods=20)
    volume_std = rolling_volume.std(ddof=0)
    data["volume_z_20"] = (data["log_volume"] - rolling_volume.mean()) / volume_std.replace(0, np.nan)
    data["kline_range_z_20"] = _rolling_zscore(data["candle_range"], 20)
    data["kline_body_z_20"] = _rolling_zscore(data["candle_body"], 20)
    data["kline_return_z_20"] = _safe_ratio(data["log_return"], data["return_std_20"])
    data["kline_atr_14"] = data["kline_true_range_pct"].rolling(14, min_periods=14).mean()
    data["kline_atr_z_60"] = _rolling_zscore(data["kline_atr_14"], 60, min_periods=20)
    data["kline_trend_strength_20"] = _safe_ratio(data["return_mean_20"], data["return_std_20"])
    data["kline_trend_regime_20"] = _ternary_regime(data["kline_trend_strength_20"], low=-0.25, high=0.25)
    data["kline_volatility_regime_60"] = _ternary_regime(data["kline_atr_z_60"], low=-0.5, high=0.5)
    data["kline_range_shock_regime"] = _shock_regime(data["kline_range_z_20"], high=1.0, extreme=2.0)
    data["kline_volume_shock_regime"] = _shock_regime(data["volume_z_20"], high=1.0, extreme=2.0)
    data["kline_gap_shock_regime"] = _shock_regime(_safe_ratio(data["kline_gap_abs"], data["return_std_20"]), high=1.0, extreme=2.0)
    data["kline_price_volume_interaction"] = data["log_return"] * data["volume_z_20"]
    data["kline_abs_return_volume_interaction"] = data["kline_return_abs"] * data["volume_z_20"]
    data["kline_trend_volume_alignment"] = data["kline_trend_regime_20"] * data["volume_z_20"]

    for horizon in horizons:
        if horizon <= 0:
            raise ValueError("all horizons must be positive")
        data[f"target_return_{horizon}"] = data["log_close"].shift(-horizon) - data["log_close"]
        data[f"target_direction_{horizon}"] = (data[f"target_return_{horizon}"] > 0).astype(float)
        data[f"target_realized_vol_{horizon}"] = _forward_realized_volatility(data["log_return"], horizon)

    return data


def build_financial_features(
    ohlcv: pd.DataFrame,
    horizons: Iterable[int] = (1, 5, 20),
    market_symbols: Iterable[str] | None = None,
    train_end: str = "2021-12-31",
    val_end: str = "2023-12-31",
) -> pd.DataFrame:
    required = {"symbol", "date", "open", "high", "low", "close", "volume"}
    missing = required - set(ohlcv.columns)
    if missing:
        raise ValueError(f"OHLCV data is missing columns: {sorted(missing)}")

    horizons = tuple(int(horizon) for horizon in horizons)
    data = ohlcv.copy()
    data["date"] = pd.to_datetime(data["date"])
    data["symbol"] = data["symbol"].astype(str)
    data["market_region"] = data["symbol"].map(_infer_market_region)
    data["theme_group"] = data["symbol"].map(_infer_theme_group)
    for column in PRICE_COLUMNS + ["volume"]:
        data[column] = pd.to_numeric(data[column], errors="coerce")
    data = data.sort_values(["symbol", "date"]).reset_index(drop=True)

    featured = pd.concat(
        [_add_symbol_features(frame, horizons) for _, frame in data.groupby("symbol", sort=False)],
        ignore_index=True,
    )

    if market_symbols is None:
        market_frame = featured
    else:
        market_symbols = set(market_symbols)
        market_frame = featured[featured["symbol"].isin(market_symbols)]
    market = (
        market_frame.groupby("date", as_index=False)["log_return"]
        .mean()
        .rename(columns={"log_return": "market_return"})
        .sort_values("date")
    )
    market["market_return_mean_20"] = market["market_return"].rolling(20, min_periods=20).mean()
    market["market_realized_vol_20"] = np.sqrt(
        market["market_return"].pow(2).rolling(20, min_periods=20).sum()
    )

    featured = featured.merge(market, on="date", how="left")
    featured["excess_return"] = featured["log_return"] - featured["market_return"]

    regional_market = (
        market_frame.groupby(["market_region", "date"], as_index=False)["log_return"]
        .mean()
        .rename(columns={"log_return": "regional_market_return"})
        .sort_values(["market_region", "date"])
    )
    regional_market["regional_market_return_mean_20"] = regional_market.groupby("market_region")[
        "regional_market_return"
    ].transform(lambda values: values.rolling(20, min_periods=20).mean())
    regional_market["regional_market_realized_vol_20"] = regional_market.groupby("market_region")[
        "regional_market_return"
    ].transform(lambda values: np.sqrt(values.pow(2).rolling(20, min_periods=20).sum()))

    featured = featured.merge(regional_market, on=["market_region", "date"], how="left")
    featured["regional_excess_return"] = featured["log_return"] - featured["regional_market_return"]
    featured["is_us_equity"] = (featured["market_region"] == "us_equity").astype(float)
    featured["is_china_equity"] = (featured["market_region"] == "china_equity").astype(float)
    featured["is_crypto"] = (featured["market_region"] == "crypto").astype(float)

    theme_market = (
        market_frame.groupby(["theme_group", "date"], as_index=False)["log_return"]
        .mean()
        .rename(columns={"log_return": "theme_market_return"})
        .sort_values(["theme_group", "date"])
    )
    theme_market["theme_market_return_mean_20"] = theme_market.groupby("theme_group")[
        "theme_market_return"
    ].transform(lambda values: values.rolling(20, min_periods=20).mean())
    theme_market["theme_market_realized_vol_20"] = theme_market.groupby("theme_group")[
        "theme_market_return"
    ].transform(lambda values: np.sqrt(values.pow(2).rolling(20, min_periods=20).sum()))

    featured = featured.merge(theme_market, on=["theme_group", "date"], how="left")
    featured["theme_excess_return"] = featured["log_return"] - featured["theme_market_return"]
    featured["is_china_ai_tech"] = (featured["theme_group"] == "china_ai_tech").astype(float)
    featured["is_china_broad"] = (featured["theme_group"] == "china_broad").astype(float)
    featured["is_us_large_cap"] = (featured["theme_group"] == "us_large_cap").astype(float)

    train_end_ts = pd.Timestamp(train_end)
    val_end_ts = pd.Timestamp(val_end)
    featured["split"] = np.select(
        [
            featured["date"] <= train_end_ts,
            (featured["date"] > train_end_ts) & (featured["date"] <= val_end_ts),
        ],
        ["train", "val"],
        default="test",
    )
    return featured


def finlite_feature_columns() -> list[str]:
    return [
        "log_return",
        "log_open_to_prev_close",
        "log_high_to_prev_close",
        "log_low_to_prev_close",
        "candle_body",
        "candle_range",
        "upper_shadow",
        "lower_shadow",
        "volume_z_20",
        "kline_close_location",
        "kline_body_to_range",
        "kline_upper_shadow_to_range",
        "kline_lower_shadow_to_range",
        "kline_shadow_balance",
        "kline_true_range_pct",
        "kline_gap_abs",
        "kline_return_abs",
        "kline_body_direction",
        "kline_return_direction",
        "kline_gap_direction",
        "kline_reversal_pressure",
        "kline_range_z_20",
        "kline_body_z_20",
        "kline_return_z_20",
        "kline_atr_14",
        "kline_atr_z_60",
        "kline_trend_strength_20",
        "kline_trend_regime_20",
        "kline_volatility_regime_60",
        "kline_range_shock_regime",
        "kline_volume_shock_regime",
        "kline_gap_shock_regime",
        "kline_price_volume_interaction",
        "kline_abs_return_volume_interaction",
        "kline_trend_volume_alignment",
        "return_mean_5",
        "return_std_5",
        "realized_vol_5",
        "return_mean_10",
        "return_std_10",
        "realized_vol_10",
        "return_mean_20",
        "return_std_20",
        "realized_vol_20",
        "market_return",
        "market_return_mean_20",
        "market_realized_vol_20",
        "excess_return",
        "regional_market_return",
        "regional_market_return_mean_20",
        "regional_market_realized_vol_20",
        "regional_excess_return",
        "is_us_equity",
        "is_china_equity",
        "is_crypto",
        "theme_market_return",
        "theme_market_return_mean_20",
        "theme_market_realized_vol_20",
        "theme_excess_return",
        "is_china_ai_tech",
        "is_china_broad",
        "is_us_large_cap",
    ]
