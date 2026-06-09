from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(PROJECT_ROOT / ".cache" / "matplotlib"))
os.environ.setdefault("HF_HOME", str(PROJECT_ROOT / ".cache" / "huggingface"))
os.environ.setdefault("HF_HUB_CACHE", str(PROJECT_ROOT / ".cache" / "huggingface" / "transformers"))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from tsfm_finance.evaluation.metrics import mae, mase, rmse
from tsfm_finance.evaluation.rolling import iter_rolling_windows
from tsfm_finance.models.baselines import historical_mean_forecast, random_walk_forecast, zero_forecast
from tsfm_finance.models.chronos import load_chronos_pipeline, predict_chronos_quantiles


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Chronos rolling evaluation on Yahoo Finance close prices.")
    parser.add_argument("--data", default=str(PROJECT_ROOT / "data" / "processed" / "yfinance_daily_ohlcv.csv"))
    parser.add_argument("--symbols", nargs="+", default=["AAPL", "NVDA", "BTC-USD"])
    parser.add_argument("--model", default="amazon/chronos-t5-tiny")
    parser.add_argument("--target", choices=["close", "log_close", "log_return"], default="log_close")
    parser.add_argument("--context-length", type=int, default=252)
    parser.add_argument("--prediction-length", type=int, default=5)
    parser.add_argument("--step", type=int, default=20)
    parser.add_argument("--max-windows", type=int, default=4)
    parser.add_argument("--num-samples", type=int, default=20)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument(
        "--output-prefix",
        default=None,
        help="Optional output filename prefix. Defaults to yfinance_<target>_h<prediction_length>.",
    )
    return parser.parse_args()


def make_target_series(frame: pd.DataFrame, target: str) -> pd.Series:
    values = frame["close"].astype(float)
    dates = pd.to_datetime(frame["date"])
    if target == "log_close":
        values = np.log(values)
    elif target == "log_return":
        values = np.log(values).diff()
    return pd.Series(values.to_numpy(), index=dates, name=target).dropna()


def final_horizon_return(context: pd.Series, values: np.ndarray, target: str) -> float:
    if target == "log_return":
        return float(np.sum(values))
    if target == "close":
        return float((values[-1] / context.iloc[-1]) - 1.0)
    return float(values[-1] - context.iloc[-1])


def baseline_predictions(context: pd.Series, prediction_length: int, target: str) -> list[tuple[str, np.ndarray]]:
    if target == "log_return":
        return [
            ("zero_return", zero_forecast(prediction_length)),
            ("historical_mean_return", historical_mean_forecast(context.to_numpy(), prediction_length)),
        ]
    return [("random_walk", random_walk_forecast(context.to_numpy(), prediction_length))]


def main() -> None:
    args = parse_args()
    forecast_dir = PROJECT_ROOT / "results" / "forecasts"
    metrics_dir = PROJECT_ROOT / "results" / "metrics"
    figure_dir = PROJECT_ROOT / "results" / "figures"
    forecast_dir.mkdir(parents=True, exist_ok=True)
    metrics_dir.mkdir(parents=True, exist_ok=True)
    figure_dir.mkdir(parents=True, exist_ok=True)

    data = pd.read_csv(args.data)
    data = data[data["symbol"].isin(args.symbols)].copy()
    data = data.sort_values(["symbol", "date"])

    pipeline, torch = load_chronos_pipeline(
        args.model,
        device=args.device,
        local_files_only=args.local_files_only,
        seed=args.seed,
    )

    forecast_rows: list[dict] = []
    metric_rows: list[dict] = []
    direction_rows: list[dict] = []
    first_plot_payload = None

    for symbol, frame in data.groupby("symbol", sort=False):
        series = make_target_series(frame, args.target)
        for window in iter_rolling_windows(
            series,
            context_length=args.context_length,
            prediction_length=args.prediction_length,
            step=args.step,
            max_windows=args.max_windows,
        ):
            (chronos_pred,) = predict_chronos_quantiles(
                pipeline,
                torch,
                window.context.to_numpy(),
                prediction_length=args.prediction_length,
                num_samples=args.num_samples,
                quantiles=(0.5,),
            )
            baselines = baseline_predictions(window.context, args.prediction_length, args.target)

            if first_plot_payload is None:
                first_baseline_name, first_baseline_pred = baselines[0]
                first_plot_payload = (
                    symbol,
                    window.context.copy(),
                    window.truth.copy(),
                    chronos_pred.copy(),
                    first_baseline_name,
                    first_baseline_pred.copy(),
                )

            true_ret = final_horizon_return(window.context, window.truth.to_numpy(), args.target)
            for model_name, pred in [(args.model, chronos_pred), *baselines]:
                pred_ret = final_horizon_return(window.context, pred, args.target)
                metric_rows.append(
                    {
                        "symbol": symbol,
                        "window_id": window.window_id,
                        "context_start": window.context.index[0],
                        "context_end": window.context.index[-1],
                        "target_start": window.truth.index[0],
                        "target_end": window.truth.index[-1],
                        "model": model_name,
                        "mae": mae(window.truth.to_numpy(), pred),
                        "rmse": rmse(window.truth.to_numpy(), pred),
                        "mase": mase(window.truth.to_numpy(), pred, window.context.to_numpy()),
                    }
                )
                direction_rows.append(
                    {
                        "symbol": symbol,
                        "window_id": window.window_id,
                        "context_start": window.context.index[0],
                        "context_end": window.context.index[-1],
                        "target_start": window.truth.index[0],
                        "target_end": window.truth.index[-1],
                        "model": model_name,
                        "true_return": true_ret,
                        "pred_return": pred_ret,
                        "direction_correct": np.sign(true_ret) == np.sign(pred_ret) if pred_ret != 0 else np.nan,
                    }
                )
                for horizon_idx, (timestamp, actual, forecast_value) in enumerate(
                    zip(window.truth.index, window.truth.to_numpy(), pred, strict=True),
                    start=1,
                ):
                    forecast_rows.append(
                        {
                            "symbol": symbol,
                            "window_id": window.window_id,
                            "model": model_name,
                            "timestamp": timestamp,
                            "horizon": horizon_idx,
                            "actual": actual,
                            "forecast": forecast_value,
                        }
                    )

    forecasts = pd.DataFrame(forecast_rows)
    window_metrics = pd.DataFrame(metric_rows)
    directions = pd.DataFrame(direction_rows)
    directions["direction_correct_numeric"] = directions["direction_correct"].map(
        {True: 1.0, False: 0.0}
    )
    metric_summary = (
        window_metrics.groupby("model", as_index=False)[["mae", "rmse", "mase"]]
        .mean()
        .sort_values("mae")
    )
    direction_summary = (
        directions.groupby("model", as_index=False)
        .agg(
            directional_accuracy=("direction_correct_numeric", "mean"),
            sample_count=("direction_correct_numeric", "count"),
            avg_true_return=("true_return", "mean"),
            avg_pred_return=("pred_return", "mean"),
        )
    )
    summary = metric_summary.merge(direction_summary, on="model", how="left")

    name = args.output_prefix or f"yfinance_{args.target}_h{args.prediction_length}"
    forecasts_path = forecast_dir / f"{name}_forecasts.csv"
    window_metrics_path = metrics_dir / f"{name}_window_metrics.csv"
    directions_path = metrics_dir / f"{name}_directions.csv"
    summary_path = metrics_dir / f"{name}_summary.csv"
    forecasts.to_csv(forecasts_path, index=False)
    window_metrics.to_csv(window_metrics_path, index=False)
    directions.to_csv(directions_path, index=False)
    summary.to_csv(summary_path, index=False)

    if first_plot_payload is not None:
        symbol, context, truth, chronos_pred, baseline_name, baseline_pred = first_plot_payload
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.plot(context.iloc[-80:].index, context.iloc[-80:].values, label="context", color="#3b4252")
        ax.plot(truth.index, truth.values, label="truth", color="#2e7d32")
        ax.plot(truth.index, chronos_pred, label=args.model, color="#1565c0")
        ax.plot(truth.index, baseline_pred, label=baseline_name, color="#8d6e63", linestyle="--")
        ax.set_title(f"{symbol} {args.target}: First Rolling Window")
        ax.set_xlabel("date")
        ax.set_ylabel(args.target)
        ax.legend()
        fig.tight_layout()
        fig.savefig(figure_dir / f"{name}_first_window.png", dpi=160)

    print(summary.to_string(index=False))
    print(f"Saved forecasts: {forecasts_path}")
    print(f"Saved summary: {summary_path}")


if __name__ == "__main__":
    main()
