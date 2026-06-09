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
from tsfm_finance.models.baselines import random_walk_forecast
from tsfm_finance.models.chronos import load_chronos_pipeline, predict_chronos_quantiles


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run a Chronos zero-shot smoke test.")
    parser.add_argument("--model", default="amazon/chronos-t5-tiny")
    parser.add_argument("--context-length", type=int, default=240)
    parser.add_argument("--prediction-length", type=int, default=20)
    parser.add_argument("--num-samples", type=int, default=20)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--seed", type=int, default=7)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    figure_dir = PROJECT_ROOT / "results" / "figures"
    metrics_dir = PROJECT_ROOT / "results" / "metrics"
    figure_dir.mkdir(parents=True, exist_ok=True)
    metrics_dir.mkdir(parents=True, exist_ok=True)

    total_length = args.context_length + args.prediction_length
    series = make_synthetic_series(n=total_length)
    context = series.iloc[: args.context_length]
    truth = series.iloc[args.context_length :]

    pipeline, torch = load_chronos_pipeline(
        args.model,
        device=args.device,
        local_files_only=args.local_files_only,
        seed=args.seed,
    )
    low, pred, high = predict_chronos_quantiles(
        pipeline,
        torch,
        context.to_numpy(),
        prediction_length=args.prediction_length,
        num_samples=args.num_samples,
    )
    naive = random_walk_forecast(context.to_numpy(), args.prediction_length)

    metrics = pd.DataFrame(
        [
            {
                "model": args.model,
                "mae": mae(truth.to_numpy(), pred),
                "rmse": rmse(truth.to_numpy(), pred),
                "mase": mase(truth.to_numpy(), pred, context.to_numpy()),
            },
            {
                "model": "random_walk",
                "mae": mae(truth.to_numpy(), naive),
                "rmse": rmse(truth.to_numpy(), naive),
                "mase": mase(truth.to_numpy(), naive, context.to_numpy()),
            },
        ]
    )
    metrics_path = metrics_dir / "chronos_smoke_test_metrics.csv"
    metrics.to_csv(metrics_path, index=False)

    fig, ax = plt.subplots(figsize=(10, 5))
    plot_context = context.iloc[-80:]
    ax.plot(plot_context.index, plot_context.values, label="context", color="#3b4252")
    ax.plot(truth.index, truth.values, label="truth", color="#2e7d32")
    ax.plot(truth.index, pred, label=args.model, color="#1565c0")
    ax.plot(truth.index, naive, label="random_walk", color="#8d6e63", linestyle="--")
    ax.fill_between(truth.index, low, high, color="#1565c0", alpha=0.15, label="80% interval")
    ax.set_title("Chronos Smoke Test")
    ax.set_xlabel("date")
    ax.set_ylabel("value")
    ax.legend()
    fig.tight_layout()

    figure_path = figure_dir / "chronos_smoke_test.png"
    fig.savefig(figure_path, dpi=160)
    print(metrics.to_string(index=False))
    print(f"Saved figure: {figure_path}")
    print(f"Saved metrics: {metrics_path}")


if __name__ == "__main__":
    main()
