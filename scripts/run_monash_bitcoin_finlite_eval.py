from __future__ import annotations

import argparse
import os
import sys
from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(PROJECT_ROOT / ".cache" / "matplotlib"))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from tsfm_finance.evaluation.metrics import mae, mase, rmse
from tsfm_finance.models.baselines import historical_mean_forecast, random_walk_forecast


@dataclass(frozen=True)
class CandidateForecast:
    name: str
    forecast: np.ndarray
    validation_mae: float | None = None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run lightweight FinLite adaptation baselines on the Monash Bitcoin benchmark."
    )
    parser.add_argument(
        "--data",
        default=str(PROJECT_ROOT / "data" / "processed" / "monash" / "bitcoin_without_missing_long.csv"),
    )
    parser.add_argument("--series-ids", nargs="+", default=None, help="Optional subset of Bitcoin series.")
    parser.add_argument("--context-length", type=int, default=512)
    parser.add_argument("--prediction-length", type=int, default=30)
    parser.add_argument("--step", type=int, default=365)
    parser.add_argument("--max-windows", type=int, default=4)
    parser.add_argument("--window-mode", choices=["tail", "rolling"], default="tail")
    parser.add_argument("--validation-length", type=int, default=None)
    parser.add_argument("--ridge-alphas", nargs="+", type=float, default=[0.1, 1.0, 10.0, 100.0])
    parser.add_argument("--lags", nargs="+", type=int, default=[1, 2, 3, 7, 14, 30])
    parser.add_argument("--rolling-windows", nargs="+", type=int, default=[7, 14, 30, 90])
    parser.add_argument("--transform", choices=["auto", "none", "log1p"], default="auto")
    parser.add_argument("--no-clip", action="store_true", help="Disable conservative transformed-scale clipping.")
    parser.add_argument("--output-prefix", default=None)
    return parser.parse_args()


def iter_windows(
    series: pd.Series,
    context_length: int,
    prediction_length: int,
    step: int,
    max_windows: int,
    mode: str,
):
    clean = series.dropna()
    last_start = len(clean) - context_length - prediction_length
    if last_start < 0:
        raise ValueError("series is too short for the requested setup")

    if mode == "rolling":
        starts = list(range(0, last_start + 1, step))
        starts = starts[:max_windows]
    else:
        first_start = max(0, last_start - step * (max_windows - 1))
        starts = list(range(first_start, last_start + 1, step))
        starts = starts[-max_windows:]

    for window_id, start in enumerate(starts):
        context = clean.iloc[start : start + context_length]
        truth = clean.iloc[start + context_length : start + context_length + prediction_length]
        yield window_id, context, truth


def safe_ratio(numerator: float, denominator: float) -> float:
    if denominator == 0 or not np.isfinite(denominator):
        return float("nan")
    return float(numerator / denominator)


def should_log1p(values: np.ndarray, requested: str) -> bool:
    if requested == "none":
        return False
    if requested == "log1p":
        return True
    return bool(np.all(values > -1.0))


def transform_values(values: np.ndarray, use_log1p: bool) -> np.ndarray:
    values = np.asarray(values, dtype=float).reshape(-1)
    if use_log1p:
        return np.log1p(np.maximum(values, -0.999999999))
    return values.copy()


def inverse_transform(values: np.ndarray, use_log1p: bool, nonnegative: bool) -> np.ndarray:
    values = np.asarray(values, dtype=float).reshape(-1)
    if use_log1p:
        out = np.expm1(values)
    else:
        out = values.copy()
    if nonnegative:
        out = np.maximum(out, 0.0)
    return out


def _safe_std(values: np.ndarray) -> float:
    if len(values) <= 1:
        return 0.0
    return float(np.std(values, ddof=0))


def make_features(history: np.ndarray, lags: list[int], rolling_windows: list[int]) -> np.ndarray:
    hist = np.asarray(history, dtype=float).reshape(-1)
    feats: list[float] = []
    for lag in lags:
        feats.append(float(hist[-lag]))

    last = float(hist[-1])
    prev = float(hist[-2]) if len(hist) >= 2 else last
    feats.extend([last - prev, np.sign(last - prev)])

    for window in rolling_windows:
        tail = hist[-window:]
        mean = float(np.mean(tail))
        std = _safe_std(tail)
        feats.extend([mean, std, last - mean])

    if len(hist) >= 8:
        feats.append(float(hist[-1] - hist[-8]))
    else:
        feats.append(0.0)
    if len(hist) >= 31:
        feats.append(float(hist[-1] - hist[-31]))
    else:
        feats.append(0.0)
    return np.asarray(feats, dtype=float)


def build_supervised(
    values: np.ndarray,
    lags: list[int],
    rolling_windows: list[int],
) -> tuple[np.ndarray, np.ndarray]:
    values = np.asarray(values, dtype=float).reshape(-1)
    start = max(max(lags, default=1), max(rolling_windows, default=1), 2)
    x_rows = []
    y_rows = []
    for idx in range(start, len(values)):
        x_rows.append(make_features(values[:idx], lags, rolling_windows))
        y_rows.append(float(values[idx]))
    if not x_rows:
        return np.empty((0, 0)), np.empty((0,))
    return np.vstack(x_rows), np.asarray(y_rows, dtype=float)


def clip_transformed_prediction(pred: float, train_values: np.ndarray) -> float:
    low = float(np.quantile(train_values, 0.005))
    high = float(np.quantile(train_values, 0.995))
    width = max(high - low, 1e-8)
    return float(np.clip(pred, low - 0.25 * width, high + 0.25 * width))


def ridge_recursive_forecast(
    context: np.ndarray,
    prediction_length: int,
    *,
    lags: list[int],
    rolling_windows: list[int],
    alphas: list[float],
    transform: str,
    clip: bool,
) -> tuple[np.ndarray, float]:
    context = np.asarray(context, dtype=float).reshape(-1)
    nonnegative = bool(np.nanmin(context) >= 0.0)
    use_log1p = should_log1p(context, transform)
    transformed = transform_values(context, use_log1p)
    if len(transformed) <= max(max(lags), max(rolling_windows), 2) + prediction_length:
        return random_walk_forecast(context, prediction_length), float("nan")

    val_len = min(prediction_length, max(8, len(transformed) // 8))
    train_core = transformed[:-val_len]
    val_truth = context[-val_len:]
    best_alpha = alphas[0]
    best_mae = float("inf")

    for alpha in alphas:
        pred = _ridge_fit_predict_transformed(
            train_core,
            val_len,
            alpha=alpha,
            lags=lags,
            rolling_windows=rolling_windows,
            clip=clip,
        )
        pred_original = inverse_transform(pred, use_log1p, nonnegative)
        val_mae = mae(val_truth, pred_original)
        if val_mae < best_mae:
            best_mae = val_mae
            best_alpha = alpha

    full_pred = _ridge_fit_predict_transformed(
        transformed,
        prediction_length,
        alpha=best_alpha,
        lags=lags,
        rolling_windows=rolling_windows,
        clip=clip,
    )
    return inverse_transform(full_pred, use_log1p, nonnegative), best_mae


def _ridge_fit_predict_transformed(
    transformed_context: np.ndarray,
    prediction_length: int,
    *,
    alpha: float,
    lags: list[int],
    rolling_windows: list[int],
    clip: bool,
) -> np.ndarray:
    x_train, y_train = build_supervised(transformed_context, lags, rolling_windows)
    if len(y_train) < 8:
        return np.repeat(transformed_context[-1], prediction_length)
    model = make_pipeline(StandardScaler(), Ridge(alpha=alpha))
    model.fit(x_train, y_train)

    history = list(map(float, transformed_context))
    preds: list[float] = []
    for _ in range(prediction_length):
        features = make_features(np.asarray(history, dtype=float), lags, rolling_windows).reshape(1, -1)
        pred = float(model.predict(features)[0])
        if clip:
            pred = clip_transformed_prediction(pred, transformed_context)
        history.append(pred)
        preds.append(pred)
    return np.asarray(preds, dtype=float)


def moving_average_forecast(context: np.ndarray, prediction_length: int, window: int) -> np.ndarray:
    values = np.asarray(context, dtype=float).reshape(-1)
    tail = values[-min(window, len(values)) :]
    return np.repeat(float(np.mean(tail)), prediction_length)


def drift_forecast(context: np.ndarray, prediction_length: int, lookback: int) -> np.ndarray:
    values = np.asarray(context, dtype=float).reshape(-1)
    lb = min(max(lookback, 1), len(values) - 1)
    slope = (values[-1] - values[-1 - lb]) / lb
    horizons = np.arange(1, prediction_length + 1, dtype=float)
    forecast = values[-1] + horizons * slope
    if np.nanmin(values) >= 0.0:
        forecast = np.maximum(forecast, 0.0)
    return forecast


def seasonal_naive_forecast(context: np.ndarray, prediction_length: int, seasonality: int = 7) -> np.ndarray:
    values = np.asarray(context, dtype=float).reshape(-1)
    if len(values) < seasonality:
        return random_walk_forecast(values, prediction_length)
    pattern = values[-seasonality:]
    reps = int(np.ceil(prediction_length / seasonality))
    return np.tile(pattern, reps)[:prediction_length]


def fixed_candidate_forecasts(
    context: np.ndarray,
    prediction_length: int,
    *,
    lags: list[int],
    rolling_windows: list[int],
    alphas: list[float],
    transform: str,
    clip: bool,
) -> list[CandidateForecast]:
    ridge_pred, ridge_val_mae = ridge_recursive_forecast(
        context,
        prediction_length,
        lags=lags,
        rolling_windows=rolling_windows,
        alphas=alphas,
        transform=transform,
        clip=clip,
    )
    return [
        CandidateForecast("finlite_ridge_ar", ridge_pred, ridge_val_mae),
        CandidateForecast("random_walk", random_walk_forecast(context, prediction_length)),
        CandidateForecast("historical_mean", historical_mean_forecast(context, prediction_length)),
        CandidateForecast("moving_average_7", moving_average_forecast(context, prediction_length, 7)),
        CandidateForecast("moving_average_30", moving_average_forecast(context, prediction_length, 30)),
        CandidateForecast("moving_average_90", moving_average_forecast(context, prediction_length, 90)),
        CandidateForecast("drift_30", drift_forecast(context, prediction_length, 30)),
        CandidateForecast("drift_90", drift_forecast(context, prediction_length, 90)),
        CandidateForecast("seasonal_naive_7", seasonal_naive_forecast(context, prediction_length, 7)),
    ]


def adaptive_forecast(
    context: np.ndarray,
    prediction_length: int,
    *,
    validation_length: int,
    lags: list[int],
    rolling_windows: list[int],
    alphas: list[float],
    transform: str,
    clip: bool,
) -> CandidateForecast:
    context = np.asarray(context, dtype=float).reshape(-1)
    val_len = min(validation_length, max(8, len(context) // 5))
    train_context = context[:-val_len]
    validation_truth = context[-val_len:]

    scored: list[tuple[str, float]] = []
    for candidate in fixed_candidate_forecasts(
        train_context,
        val_len,
        lags=lags,
        rolling_windows=rolling_windows,
        alphas=alphas,
        transform=transform,
        clip=clip,
    ):
        scored.append((candidate.name, mae(validation_truth, candidate.forecast)))

    score_frame = pd.DataFrame(scored, columns=["name", "validation_mae"]).sort_values("validation_mae")
    full_candidates = {
        candidate.name: candidate
        for candidate in fixed_candidate_forecasts(
            context,
            prediction_length,
            lags=lags,
            rolling_windows=rolling_windows,
            alphas=alphas,
            transform=transform,
            clip=clip,
        )
    }

    top = score_frame.head(3).copy()
    eps = max(float(top["validation_mae"].min()) * 0.05, 1e-8)
    weights = 1.0 / (top["validation_mae"].to_numpy(dtype=float) + eps)
    weights = weights / weights.sum()
    forecast = np.zeros(prediction_length, dtype=float)
    for weight, name in zip(weights, top["name"], strict=True):
        forecast += float(weight) * full_candidates[str(name)].forecast

    return CandidateForecast(
        "finlite_adaptive",
        forecast,
        float(score_frame["validation_mae"].min()),
    )


def main() -> None:
    args = parse_args()
    forecast_dir = PROJECT_ROOT / "results" / "forecasts"
    metrics_dir = PROJECT_ROOT / "results" / "metrics"
    figure_dir = PROJECT_ROOT / "results" / "figures"
    forecast_dir.mkdir(parents=True, exist_ok=True)
    metrics_dir.mkdir(parents=True, exist_ok=True)
    figure_dir.mkdir(parents=True, exist_ok=True)

    data = pd.read_csv(args.data)
    if args.series_ids is not None:
        data = data[data["series_id"].isin(args.series_ids)].copy()
    if data.empty:
        raise SystemExit("No rows left after applying --series-ids.")
    data["timestamp"] = pd.to_datetime(data["timestamp"], utc=True)
    data["value"] = pd.to_numeric(data["value"], errors="coerce")
    data = data.sort_values(["series_id", "timestamp"])

    validation_length = args.validation_length or args.prediction_length
    forecast_rows: list[dict] = []
    metric_rows: list[dict] = []
    selection_rows: list[dict] = []
    first_plot_payload = None

    for series_id, frame in data.groupby("series_id", sort=False):
        series = pd.Series(frame["value"].to_numpy(dtype=float), index=frame["timestamp"], name=series_id)
        try:
            windows = list(
                iter_windows(
                    series,
                    context_length=args.context_length,
                    prediction_length=args.prediction_length,
                    step=args.step,
                    max_windows=args.max_windows,
                    mode=args.window_mode,
                )
            )
        except ValueError as exc:
            print(f"Skipping {series_id}: {exc}")
            continue

        for window_id, context, truth in windows:
            context_values = context.to_numpy(dtype=float)
            truth_values = truth.to_numpy(dtype=float)
            candidates = fixed_candidate_forecasts(
                context_values,
                args.prediction_length,
                lags=args.lags,
                rolling_windows=args.rolling_windows,
                alphas=args.ridge_alphas,
                transform=args.transform,
                clip=not args.no_clip,
            )
            adaptive = adaptive_forecast(
                context_values,
                args.prediction_length,
                validation_length=validation_length,
                lags=args.lags,
                rolling_windows=args.rolling_windows,
                alphas=args.ridge_alphas,
                transform=args.transform,
                clip=not args.no_clip,
            )
            candidates = [adaptive, *candidates]

            if first_plot_payload is None:
                first_plot_payload = (
                    series_id,
                    context.copy(),
                    truth.copy(),
                    adaptive.forecast.copy(),
                    random_walk_forecast(context_values, args.prediction_length),
                )

            rw_forecast = next(candidate.forecast for candidate in candidates if candidate.name == "random_walk")
            rw_mae = mae(truth_values, rw_forecast)
            for candidate in candidates:
                model_mae = mae(truth_values, candidate.forecast)
                metric_rows.append(
                    {
                        "series_id": series_id,
                        "window_id": window_id,
                        "target_start": truth.index[0],
                        "target_end": truth.index[-1],
                        "model": candidate.name,
                        "mae": model_mae,
                        "rmse": rmse(truth_values, candidate.forecast),
                        "mase": mase(truth_values, candidate.forecast, context_values),
                        "scaled_mae_vs_random_walk": safe_ratio(model_mae, rw_mae),
                        "internal_validation_mae": candidate.validation_mae,
                    }
                )
                if candidate.validation_mae is not None:
                    selection_rows.append(
                        {
                            "series_id": series_id,
                            "window_id": window_id,
                            "model": candidate.name,
                            "internal_validation_mae": candidate.validation_mae,
                        }
                    )
                for horizon_idx, (timestamp, actual, forecast_value) in enumerate(
                    zip(truth.index, truth_values, candidate.forecast, strict=True),
                    start=1,
                ):
                    forecast_rows.append(
                        {
                            "series_id": series_id,
                            "window_id": window_id,
                            "model": candidate.name,
                            "timestamp": timestamp,
                            "horizon": horizon_idx,
                            "actual": actual,
                            "forecast": forecast_value,
                        }
                    )

    forecasts = pd.DataFrame(forecast_rows)
    window_metrics = pd.DataFrame(metric_rows)
    summary = (
        window_metrics.groupby("model", as_index=False)
        .agg(
            mean_mae=("mae", "mean"),
            mean_rmse=("rmse", "mean"),
            mean_mase=("mase", "mean"),
            mean_scaled_mae_vs_random_walk=("scaled_mae_vs_random_walk", "mean"),
            median_scaled_mae_vs_random_walk=("scaled_mae_vs_random_walk", "median"),
            window_count=("mae", "count"),
        )
        .sort_values("mean_scaled_mae_vs_random_walk")
    )
    by_series = (
        window_metrics.groupby(["series_id", "model"], as_index=False)
        .agg(
            mean_mae=("mae", "mean"),
            mean_mase=("mase", "mean"),
            mean_scaled_mae_vs_random_walk=("scaled_mae_vs_random_walk", "mean"),
            window_count=("mae", "count"),
        )
        .sort_values(["series_id", "mean_scaled_mae_vs_random_walk"])
    )

    prefix = args.output_prefix or f"monash_bitcoin_finlite_h{args.prediction_length}"
    forecasts_path = forecast_dir / f"{prefix}_forecasts.csv"
    window_metrics_path = metrics_dir / f"{prefix}_window_metrics.csv"
    by_series_path = metrics_dir / f"{prefix}_by_series.csv"
    summary_path = metrics_dir / f"{prefix}_summary.csv"
    selection_path = metrics_dir / f"{prefix}_internal_selection.csv"
    forecasts.to_csv(forecasts_path, index=False)
    window_metrics.to_csv(window_metrics_path, index=False)
    by_series.to_csv(by_series_path, index=False)
    summary.to_csv(summary_path, index=False)
    pd.DataFrame(selection_rows).to_csv(selection_path, index=False)

    if first_plot_payload is not None:
        series_id, context, truth, adaptive_pred, random_walk_pred = first_plot_payload
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.plot(context.iloc[-160:].index, context.iloc[-160:].values, label="context", color="#3b4252")
        ax.plot(truth.index, truth.values, label="truth", color="#2e7d32")
        ax.plot(truth.index, adaptive_pred, label="finlite_adaptive", color="#c62828")
        ax.plot(truth.index, random_walk_pred, label="random_walk", color="#8d6e63", linestyle="--")
        ax.set_title(f"Monash Bitcoin {series_id}: FinLite First Evaluation Window")
        ax.set_xlabel("date")
        ax.set_ylabel("value")
        ax.legend()
        fig.tight_layout()
        fig.savefig(figure_dir / f"{prefix}_first_window.png", dpi=160)

    print(summary.to_string(index=False))
    print(f"Saved summary: {summary_path}")
    print(f"Saved by-series metrics: {by_series_path}")


if __name__ == "__main__":
    main()
