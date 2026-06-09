from __future__ import annotations

import argparse
import math
import os
import random
import sys
from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(PROJECT_ROOT / ".cache" / "matplotlib"))

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from tsfm_finance.evaluation.metrics import mae, mase, rmse
from tsfm_finance.models.baselines import historical_mean_forecast, random_walk_forecast
from tsfm_finance.models.finlite import FinancialPatchTSTMoE


@dataclass(frozen=True)
class ForecastResult:
    raw_forecast: np.ndarray
    shrunk_forecast: np.ndarray
    alpha: float
    validation_mae: float
    raw_validation_mae: float
    random_walk_validation_mae: float


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run an IC-MoE PatchTST local forecasting adapter on Monash Bitcoin. "
            "The adapter reuses the project's PatchTST-MoE architecture, but trains only on each "
            "evaluation context and uses an inner validation segment for residual shrinkage."
        )
    )
    parser.add_argument(
        "--data",
        default=str(PROJECT_ROOT / "data" / "processed" / "monash" / "bitcoin_without_missing_long.csv"),
    )
    parser.add_argument("--series-ids", nargs="+", default=None)
    parser.add_argument("--context-length", type=int, default=512)
    parser.add_argument("--model-context-length", type=int, default=128)
    parser.add_argument("--prediction-length", type=int, default=30)
    parser.add_argument("--step", type=int, default=365)
    parser.add_argument("--max-windows", type=int, default=4)
    parser.add_argument("--window-mode", choices=["tail", "rolling"], default="tail")
    parser.add_argument("--validation-length", type=int, default=30)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=8e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--d-model", type=int, default=32)
    parser.add_argument("--num-layers", type=int, default=1)
    parser.add_argument("--num-heads", type=int, default=4)
    parser.add_argument("--dropout", type=float, default=0.05)
    parser.add_argument("--head-hidden", type=int, default=64)
    parser.add_argument("--moe-experts", type=int, default=3)
    parser.add_argument("--gate-temperature", type=float, default=0.8)
    parser.add_argument("--patch-length", type=int, default=16)
    parser.add_argument("--patch-stride", type=int, default=8)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--alpha-grid", type=float, nargs="+", default=[0.0, 0.10, 0.25, 0.50, 0.75, 1.0])
    parser.add_argument("--transform", choices=["auto", "none", "log1p"], default="auto")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--output-prefix", default="monash_bitcoin_ic_moe_patchtst_h30_tail4")
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(raw: str) -> torch.device:
    if raw != "auto":
        return torch.device(raw)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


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
        starts = list(range(0, last_start + 1, step))[:max_windows]
    else:
        first_start = max(0, last_start - step * (max_windows - 1))
        starts = list(range(first_start, last_start + 1, step))[-max_windows:]
    for window_id, start in enumerate(starts):
        context = clean.iloc[start : start + context_length]
        truth = clean.iloc[start + context_length : start + context_length + prediction_length]
        yield window_id, context, truth


def should_log1p(values: np.ndarray, requested: str) -> bool:
    if requested == "none":
        return False
    if requested == "log1p":
        return True
    return bool(np.nanmin(values) > -1.0)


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


def build_supervised(values_norm: np.ndarray, context_length: int, prediction_length: int) -> tuple[np.ndarray, np.ndarray]:
    x_rows: list[np.ndarray] = []
    y_rows: list[np.ndarray] = []
    last_start = len(values_norm) - context_length - prediction_length
    for start in range(max(0, last_start + 1)):
        context = values_norm[start : start + context_length]
        future = values_norm[start + context_length : start + context_length + prediction_length]
        y_rows.append(future - context[-1])
        x_rows.append(context[:, None])
    if not x_rows:
        return np.empty((0, context_length, 1), dtype=np.float32), np.empty((0, prediction_length), dtype=np.float32)
    return np.stack(x_rows).astype(np.float32), np.stack(y_rows).astype(np.float32)


def train_patchtst_moe(
    values: np.ndarray,
    args: argparse.Namespace,
    device: torch.device,
    seed: int,
) -> tuple[FinancialPatchTSTMoE, dict[str, float]]:
    set_seed(seed)
    use_log1p = should_log1p(values, args.transform)
    transformed = transform_values(values, use_log1p)
    center = float(np.nanmean(transformed))
    scale = float(np.nanstd(transformed))
    if not math.isfinite(scale) or scale <= 1e-8:
        scale = 1.0
    values_norm = (transformed - center) / scale
    x, y = build_supervised(values_norm, args.model_context_length, args.prediction_length)
    if len(y) < 16:
        raise ValueError("not enough inner training samples for PatchTST-MoE local adapter")

    split = max(8, int(len(y) * 0.8))
    split = min(split, len(y) - 1)
    train_ds = TensorDataset(torch.from_numpy(x[:split]), torch.from_numpy(y[:split]))
    val_x = torch.from_numpy(x[split:]).to(device)
    val_y = torch.from_numpy(y[split:]).to(device)
    generator = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, generator=generator)

    model = FinancialPatchTSTMoE(
        input_dim=1,
        context_length=args.model_context_length,
        horizon_count=args.prediction_length,
        patch_length=args.patch_length,
        patch_stride=args.patch_stride,
        d_model=args.d_model,
        num_layers=args.num_layers,
        num_heads=args.num_heads,
        dropout=args.dropout,
        head_hidden=args.head_hidden,
        expert_count=args.moe_experts,
        gate_temperature=args.gate_temperature,
        pooling="attention",
        horizon_specific_gate=True,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    loss_fn = nn.SmoothL1Loss(beta=0.5)
    best_state = None
    best_val = float("inf")
    stale = 0
    for _epoch in range(args.epochs):
        model.train()
        for xb, yb in train_loader:
            xb = xb.to(device)
            yb = yb.to(device)
            optimizer.zero_grad(set_to_none=True)
            out = model(xb)
            loss = loss_fn(out["return_path"], yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        model.eval()
        with torch.no_grad():
            val_pred = model(val_x)["return_path"]
            val_loss = float(loss_fn(val_pred, val_y).detach().cpu())
        if val_loss < best_val - 1e-5:
            best_val = val_loss
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            stale = 0
        else:
            stale += 1
            if stale >= args.patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    meta = {
        "center": center,
        "scale": scale,
        "use_log1p": float(use_log1p),
        "inner_val_loss": best_val,
    }
    return model, meta


def predict_patchtst_moe(
    model: FinancialPatchTSTMoE,
    values: np.ndarray,
    meta: dict[str, float],
    args: argparse.Namespace,
    device: torch.device,
) -> np.ndarray:
    use_log1p = bool(meta["use_log1p"])
    transformed = transform_values(values, use_log1p)
    values_norm = (transformed - meta["center"]) / meta["scale"]
    x = values_norm[-args.model_context_length :][None, :, None].astype(np.float32)
    model.eval()
    with torch.no_grad():
        delta = model(torch.from_numpy(x).to(device))["return_path"].detach().cpu().numpy().reshape(-1)
    forecast_norm = values_norm[-1] + delta
    forecast_transformed = forecast_norm * meta["scale"] + meta["center"]
    return inverse_transform(forecast_transformed, use_log1p, bool(np.nanmin(values) >= 0.0))


def fit_predict_with_shrinkage(
    context: np.ndarray,
    args: argparse.Namespace,
    device: torch.device,
    seed: int,
) -> ForecastResult:
    context = np.asarray(context, dtype=float).reshape(-1)
    val_len = min(args.validation_length, max(8, len(context) // 5))
    fit_context = context[:-val_len]
    validation_truth = context[-val_len:]

    val_args = argparse.Namespace(**vars(args))
    val_args.prediction_length = val_len
    val_model, val_meta = train_patchtst_moe(fit_context, val_args, device, seed=seed)
    raw_val = predict_patchtst_moe(val_model, fit_context, val_meta, val_args, device)
    rw_val = random_walk_forecast(fit_context, val_len)
    raw_val_mae = mae(validation_truth, raw_val)
    rw_val_mae = mae(validation_truth, rw_val)

    best_alpha = 0.0
    best_val_mae = rw_val_mae
    for alpha in args.alpha_grid:
        pred = rw_val + float(alpha) * (raw_val - rw_val)
        current = mae(validation_truth, pred)
        if current < best_val_mae:
            best_alpha = float(alpha)
            best_val_mae = current

    full_model, full_meta = train_patchtst_moe(context, args, device, seed=seed + 10_000)
    raw_forecast = predict_patchtst_moe(full_model, context, full_meta, args, device)
    rw_forecast = random_walk_forecast(context, args.prediction_length)
    shrunk_forecast = rw_forecast + best_alpha * (raw_forecast - rw_forecast)

    return ForecastResult(
        raw_forecast=raw_forecast,
        shrunk_forecast=shrunk_forecast,
        alpha=best_alpha,
        validation_mae=best_val_mae,
        raw_validation_mae=raw_val_mae,
        random_walk_validation_mae=rw_val_mae,
    )


def safe_ratio(numerator: float, denominator: float) -> float:
    if denominator == 0.0 or not np.isfinite(denominator):
        return float("nan")
    return float(numerator / denominator)


def main() -> None:
    args = parse_args()
    device = resolve_device(args.device)
    torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))

    forecast_dir = PROJECT_ROOT / "results" / "forecasts"
    metrics_dir = PROJECT_ROOT / "results" / "metrics"
    forecast_dir.mkdir(parents=True, exist_ok=True)
    metrics_dir.mkdir(parents=True, exist_ok=True)

    data = pd.read_csv(args.data)
    if args.series_ids is not None:
        data = data[data["series_id"].isin(args.series_ids)].copy()
    if data.empty:
        raise SystemExit("No rows left after applying --series-ids.")
    data["timestamp"] = pd.to_datetime(data["timestamp"], utc=True)
    data["value"] = pd.to_numeric(data["value"], errors="coerce")
    data = data.sort_values(["series_id", "timestamp"])

    forecast_rows: list[dict] = []
    metric_rows: list[dict] = []
    selection_rows: list[dict] = []
    model_label = "ic_moe_patchtst_local_adapter"
    raw_label = "ic_moe_patchtst_raw_residual"

    for series_idx, (series_id, frame) in enumerate(data.groupby("series_id", sort=False)):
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
            seed = args.seed + series_idx * 1009 + window_id * 37
            try:
                result = fit_predict_with_shrinkage(context_values, args, device, seed=seed)
            except Exception as exc:
                print(f"Fallback to random walk for {series_id} window={window_id}: {exc}")
                rw = random_walk_forecast(context_values, args.prediction_length)
                result = ForecastResult(rw, rw, 0.0, float("nan"), float("nan"), float("nan"))

            candidates = [
                (model_label, result.shrunk_forecast),
                (raw_label, result.raw_forecast),
                ("random_walk", random_walk_forecast(context_values, args.prediction_length)),
                ("historical_mean", historical_mean_forecast(context_values, args.prediction_length)),
            ]
            rw_forecast = dict(candidates)["random_walk"]
            rw_mae = mae(truth_values, rw_forecast)
            selection_rows.append(
                {
                    "series_id": series_id,
                    "window_id": window_id,
                    "alpha": result.alpha,
                    "validation_mae": result.validation_mae,
                    "raw_validation_mae": result.raw_validation_mae,
                    "random_walk_validation_mae": result.random_walk_validation_mae,
                    "target_start": truth.index[0],
                    "target_end": truth.index[-1],
                }
            )
            for model_name, forecast in candidates:
                model_mae = mae(truth_values, forecast)
                metric_rows.append(
                    {
                        "series_id": series_id,
                        "window_id": window_id,
                        "target_start": truth.index[0],
                        "target_end": truth.index[-1],
                        "model": model_name,
                        "mae": model_mae,
                        "rmse": rmse(truth_values, forecast),
                        "mase": mase(truth_values, forecast, context_values),
                        "scaled_mae_vs_random_walk": safe_ratio(model_mae, rw_mae),
                    }
                )
                for horizon_idx, (timestamp, actual, forecast_value) in enumerate(
                    zip(truth.index, truth_values, forecast, strict=True),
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
            print(
                f"{series_id} window={window_id} alpha={result.alpha:.2f} "
                f"adapter_scaled={safe_ratio(mae(truth_values, result.shrunk_forecast), rw_mae):.4f}"
            )

    forecasts = pd.DataFrame(forecast_rows)
    window_metrics = pd.DataFrame(metric_rows)
    if window_metrics.empty:
        raise SystemExit("No metrics were produced.")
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
    selection = pd.DataFrame(selection_rows)

    prefix = args.output_prefix
    forecasts.to_csv(forecast_dir / f"{prefix}_forecasts.csv", index=False)
    window_metrics.to_csv(metrics_dir / f"{prefix}_window_metrics.csv", index=False)
    by_series.to_csv(metrics_dir / f"{prefix}_by_series.csv", index=False)
    summary.to_csv(metrics_dir / f"{prefix}_summary.csv", index=False)
    selection.to_csv(metrics_dir / f"{prefix}_selection.csv", index=False)
    print(summary.to_string(index=False))
    print(f"Saved prefix: {prefix}")


if __name__ == "__main__":
    main()
