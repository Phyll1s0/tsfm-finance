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

from tsfm_finance.data.synthetic import make_synthetic_series
from tsfm_finance.evaluation.metrics import mae, mase, rmse
from tsfm_finance.evaluation.rolling import iter_rolling_windows
from tsfm_finance.models.baselines import random_walk_forecast
from tsfm_finance.models.chronos import load_chronos_pipeline, predict_chronos_quantiles


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run rolling evaluation on a synthetic series.")
    parser.add_argument("--model", default="amazon/chronos-t5-tiny")
    parser.add_argument("--series-length", type=int, default=420)
    parser.add_argument("--context-length", type=int, default=180)
    parser.add_argument("--prediction-length", type=int, default=20)
    parser.add_argument("--step", type=int, default=20)
    parser.add_argument("--max-windows", type=int, default=8)
    parser.add_argument("--num-samples", type=int, default=20)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--seed", type=int, default=7)
    return parser.parse_args()


def predict_chronos(pipeline, torch, context: pd.Series, args: argparse.Namespace) -> np.ndarray:
    (median,) = predict_chronos_quantiles(
        pipeline,
        torch,
        context.to_numpy(),
        prediction_length=args.prediction_length,
        num_samples=args.num_samples,
        quantiles=(0.5,),
    )
    return median


def main() -> None:
    args = parse_args()
    forecast_dir = PROJECT_ROOT / "results" / "forecasts"
    metrics_dir = PROJECT_ROOT / "results" / "metrics"
    figure_dir = PROJECT_ROOT / "results" / "figures"
    forecast_dir.mkdir(parents=True, exist_ok=True)
    metrics_dir.mkdir(parents=True, exist_ok=True)
    figure_dir.mkdir(parents=True, exist_ok=True)

    series = make_synthetic_series(n=args.series_length, seed=args.seed)
    pipeline, torch = load_chronos_pipeline(
        args.model,
        device=args.device,
        local_files_only=args.local_files_only,
        seed=args.seed,
    )

    forecast_rows: list[dict] = []
    metric_rows: list[dict] = []
    first_plot_payload = None

    for window in iter_rolling_windows(
        series,
        context_length=args.context_length,
        prediction_length=args.prediction_length,
        step=args.step,
        max_windows=args.max_windows,
    ):
        chronos_pred = predict_chronos(pipeline, torch, window.context, args)
        naive_pred = random_walk_forecast(window.context.to_numpy(), args.prediction_length)

        if first_plot_payload is None:
            first_plot_payload = (window.context.copy(), window.truth.copy(), chronos_pred.copy(), naive_pred.copy())

        for model_name, pred in [(args.model, chronos_pred), ("random_walk", naive_pred)]:
            metric_rows.append(
                {
                    "window_id": window.window_id,
                    "model": model_name,
                    "mae": mae(window.truth.to_numpy(), pred),
                    "rmse": rmse(window.truth.to_numpy(), pred),
                    "mase": mase(window.truth.to_numpy(), pred, window.context.to_numpy()),
                }
            )
            for horizon_idx, (timestamp, actual, forecast_value) in enumerate(
                zip(window.truth.index, window.truth.to_numpy(), pred, strict=True),
                start=1,
            ):
                forecast_rows.append(
                    {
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
    summary = (
        window_metrics.groupby("model", as_index=False)[["mae", "rmse", "mase"]]
        .mean()
        .sort_values("mae")
    )

    forecasts_path = forecast_dir / "synthetic_rolling_forecasts.csv"
    window_metrics_path = metrics_dir / "synthetic_rolling_window_metrics.csv"
    summary_path = metrics_dir / "synthetic_rolling_summary.csv"
    forecasts.to_csv(forecasts_path, index=False)
    window_metrics.to_csv(window_metrics_path, index=False)
    summary.to_csv(summary_path, index=False)

    if first_plot_payload is not None:
        context, truth, chronos_pred, naive_pred = first_plot_payload
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.plot(context.iloc[-80:].index, context.iloc[-80:].values, label="context", color="#3b4252")
        ax.plot(truth.index, truth.values, label="truth", color="#2e7d32")
        ax.plot(truth.index, chronos_pred, label=args.model, color="#1565c0")
        ax.plot(truth.index, naive_pred, label="random_walk", color="#8d6e63", linestyle="--")
        ax.set_title("Synthetic Rolling Evaluation: First Window")
        ax.set_xlabel("date")
        ax.set_ylabel("value")
        ax.legend()
        fig.tight_layout()
        fig.savefig(figure_dir / "synthetic_rolling_first_window.png", dpi=160)

    print(summary.to_string(index=False))
    print(f"Saved forecasts: {forecasts_path}")
    print(f"Saved window metrics: {window_metrics_path}")
    print(f"Saved summary: {summary_path}")


if __name__ == "__main__":
    main()
