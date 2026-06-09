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
from tsfm_finance.models.baselines import historical_mean_forecast, random_walk_forecast


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run TimesFM on the Monash Bitcoin benchmark dataset.")
    parser.add_argument(
        "--data",
        default=str(PROJECT_ROOT / "data" / "processed" / "monash" / "bitcoin_without_missing_long.csv"),
    )
    parser.add_argument("--series-ids", nargs="+", default=None, help="Optional subset of Bitcoin series.")
    parser.add_argument("--model", default="google/timesfm-2.5-200m-pytorch")
    parser.add_argument("--context-length", type=int, default=512)
    parser.add_argument("--prediction-length", type=int, default=30)
    parser.add_argument("--step", type=int, default=365)
    parser.add_argument("--max-windows", type=int, default=4)
    parser.add_argument("--window-mode", choices=["tail", "rolling"], default="tail")
    parser.add_argument("--backend", choices=["cpu", "gpu"], default="cpu")
    parser.add_argument("--local-files-only", action="store_true")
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


def load_timesfm(model_name: str, context_length: int, prediction_length: int, backend: str, local_files_only: bool):
    try:
        import timesfm
    except ImportError as exc:
        raise ImportError(
            "Could not import timesfm. Install the official package, for example: "
            "uv run --with timesfm --with torch ..."
        ) from exc

    if hasattr(timesfm, "TimesFM_2p5_200M_torch"):
        load_kwargs = {"local_files_only": True} if local_files_only else {}
        try:
            model = timesfm.TimesFM_2p5_200M_torch.from_pretrained(model_name, **load_kwargs)
        except TypeError:
            if local_files_only:
                raise TypeError("This TimesFM package does not support local_files_only for from_pretrained.")
            model = timesfm.TimesFM_2p5_200M_torch.from_pretrained(model_name)

        model.compile(
            timesfm.ForecastConfig(
                max_context=context_length,
                max_horizon=prediction_length,
                normalize_inputs=True,
                use_continuous_quantile_head=True,
                force_flip_invariance=True,
                infer_is_positive=True,
                fix_quantile_crossing=True,
            )
        )
        return "timesfm_2p5", model

    if hasattr(timesfm, "TimesFm"):
        if hasattr(timesfm, "TimesFmHparams") and hasattr(timesfm, "TimesFmCheckpoint"):
            model = timesfm.TimesFm(
                hparams=timesfm.TimesFmHparams(
                    context_len=context_length,
                    horizon_len=prediction_length,
                    input_patch_len=32,
                    output_patch_len=128,
                    num_layers=20,
                    num_heads=16,
                    model_dims=1280,
                    backend=backend,
                    point_forecast_mode="median",
                ),
                checkpoint=timesfm.TimesFmCheckpoint(
                    version="torch",
                    huggingface_repo_id=model_name,
                ),
            )
        else:
            model = timesfm.TimesFm(
                context_len=context_length,
                horizon_len=prediction_length,
                input_patch_len=32,
                output_patch_len=128,
                num_layers=20,
                model_dims=1280,
                backend=backend,
            )
            try:
                model.load_from_checkpoint(repo_id=model_name)
            except TypeError:
                model.load_from_checkpoint(checkpoint_path=model_name)
        return "timesfm_legacy", model

    raise RuntimeError("Unsupported timesfm package: neither TimesFM_2p5_200M_torch nor TimesFm is available.")


def predict_timesfm(model_handle, context: np.ndarray, prediction_length: int) -> np.ndarray:
    model_kind, model = model_handle
    context = np.asarray(context, dtype=np.float32)

    if model_kind == "timesfm_2p5":
        point_forecast, _quantile_forecast = model.forecast(horizon=prediction_length, inputs=[context])
        return np.asarray(point_forecast[0], dtype=float)[:prediction_length]

    try:
        point_forecast, _quantile_forecast = model.forecast(inputs=[context], freq=[0])
    except TypeError:
        point_forecast, _quantile_forecast = model.forecast([context], freq=[0])
    return np.asarray(point_forecast[0], dtype=float)[:prediction_length]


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

    model_handle = load_timesfm(
        model_name=args.model,
        context_length=args.context_length,
        prediction_length=args.prediction_length,
        backend=args.backend,
        local_files_only=args.local_files_only,
    )

    forecast_rows: list[dict] = []
    metric_rows: list[dict] = []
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
            timesfm_pred = predict_timesfm(model_handle, context.to_numpy(), args.prediction_length)
            baselines = [
                ("random_walk", random_walk_forecast(context.to_numpy(), args.prediction_length)),
                ("historical_mean", historical_mean_forecast(context.to_numpy(), args.prediction_length)),
            ]

            if first_plot_payload is None:
                first_plot_payload = (
                    series_id,
                    context.copy(),
                    truth.copy(),
                    timesfm_pred.copy(),
                    baselines[0][1].copy(),
                )

            rw_mae = mae(truth.to_numpy(), baselines[0][1])
            for model_name, pred in [(args.model, timesfm_pred), *baselines]:
                model_mae = mae(truth.to_numpy(), pred)
                metric_rows.append(
                    {
                        "series_id": series_id,
                        "window_id": window_id,
                        "target_start": truth.index[0],
                        "target_end": truth.index[-1],
                        "model": model_name,
                        "mae": model_mae,
                        "rmse": rmse(truth.to_numpy(), pred),
                        "mase": mase(truth.to_numpy(), pred, context.to_numpy()),
                        "scaled_mae_vs_random_walk": safe_ratio(model_mae, rw_mae),
                    }
                )
                for horizon_idx, (timestamp, actual, forecast_value) in enumerate(
                    zip(truth.index, truth.to_numpy(), pred, strict=True),
                    start=1,
                ):
                    forecast_rows.append(
                        {
                            "series_id": series_id,
                            "window_id": window_id,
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

    prefix = args.output_prefix or f"monash_bitcoin_timesfm_h{args.prediction_length}"
    forecasts_path = forecast_dir / f"{prefix}_forecasts.csv"
    window_metrics_path = metrics_dir / f"{prefix}_window_metrics.csv"
    by_series_path = metrics_dir / f"{prefix}_by_series.csv"
    summary_path = metrics_dir / f"{prefix}_summary.csv"
    forecasts.to_csv(forecasts_path, index=False)
    window_metrics.to_csv(window_metrics_path, index=False)
    by_series.to_csv(by_series_path, index=False)
    summary.to_csv(summary_path, index=False)

    if first_plot_payload is not None:
        series_id, context, truth, timesfm_pred, random_walk_pred = first_plot_payload
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.plot(context.iloc[-160:].index, context.iloc[-160:].values, label="context", color="#3b4252")
        ax.plot(truth.index, truth.values, label="truth", color="#2e7d32")
        ax.plot(truth.index, timesfm_pred, label=args.model, color="#6a1b9a")
        ax.plot(truth.index, random_walk_pred, label="random_walk", color="#8d6e63", linestyle="--")
        ax.set_title(f"Monash Bitcoin {series_id}: First Evaluation Window")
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
