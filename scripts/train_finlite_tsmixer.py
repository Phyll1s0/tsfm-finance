from __future__ import annotations

import argparse
import copy
import contextlib
import os
import random
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(PROJECT_ROOT / ".cache" / "matplotlib"))

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader

SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from tsfm_finance.data.features import finlite_feature_columns
from tsfm_finance.data.sequences import FinLiteSequenceDataset
from tsfm_finance.evaluation.metrics import mae, rmse
from tsfm_finance.models.finlite import FinLiteTSMixer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a FinLite TSMixer-small model on market-aware OHLCV features.")
    parser.add_argument(
        "--features",
        default=str(PROJECT_ROOT / "data" / "processed" / "yfinance_finlite_stock_features.csv"),
    )
    parser.add_argument("--horizon", type=int, default=5)
    parser.add_argument(
        "--target-transform",
        choices=["raw", "cross_sectional_demean", "cross_sectional_zscore"],
        default="raw",
        help="Train the return head on raw future returns or same-date relative returns.",
    )
    parser.add_argument("--context-length", type=int, default=60)
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--d-model", type=int, default=64)
    parser.add_argument("--num-blocks", type=int, default=3)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--direction-weight", type=float, default=0.05)
    parser.add_argument("--volatility-weight", type=float, default=0.05)
    parser.add_argument("--rank-weight", type=float, default=0.0)
    parser.add_argument("--rank-margin", type=float, default=0.0)
    parser.add_argument("--rank-temperature", type=float, default=1.0)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--patience", type=int, default=6)
    parser.add_argument("--clip-features", type=float, default=8.0)
    parser.add_argument("--batch-mode", choices=["random", "date"], default="random")
    parser.add_argument(
        "--date-batch-count",
        type=int,
        default=16,
        help="Number of origin-date cross sections packed into one training batch when --batch-mode=date.",
    )
    parser.add_argument("--device", default="auto")
    parser.add_argument("--amp", action="store_true", help="Use CUDA automatic mixed precision when running on GPU.")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--model-name", default="finlite_tsmixer")
    parser.add_argument("--selection-metric", choices=["val_mae", "val_rank_ic"], default="val_mae")
    parser.add_argument("--output-prefix", default=None, help="Defaults to finlite_tsmixer_h<horizon>.")
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(device: str) -> torch.device:
    if device != "auto":
        return torch.device(device)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def cuda_name(device: torch.device) -> str:
    if device.type != "cuda" or not torch.cuda.is_available():
        return ""
    return str(torch.cuda.get_device_name(device))


def normalize_features(data: pd.DataFrame, feature_cols: list[str], clip: float) -> pd.DataFrame:
    train = data[data["split"] == "train"]
    mean = train[feature_cols].mean()
    std = train[feature_cols].std(ddof=0).replace(0, np.nan).fillna(1.0)
    normalized = data.copy()
    normalized[feature_cols] = (normalized[feature_cols] - mean) / std
    normalized[feature_cols] = normalized[feature_cols].clip(lower=-clip, upper=clip)
    return normalized


def add_training_targets(data: pd.DataFrame, horizon: int, transform: str) -> pd.DataFrame:
    target_col = f"target_return_{horizon}"
    if target_col not in data.columns:
        raise ValueError(f"Missing target column: {target_col}")

    data = data.copy()
    if transform == "raw":
        data["train_target_return"] = data[target_col]
    else:
        grouped = data.groupby("date")[target_col]
        center = grouped.transform("mean")
        if transform == "cross_sectional_demean":
            data["train_target_return"] = data[target_col] - center
        else:
            scale = grouped.transform(lambda values: values.std(ddof=0)).replace(0, np.nan)
            data["train_target_return"] = ((data[target_col] - center) / scale).fillna(0.0)

    data["train_target_direction"] = (data["train_target_return"] > 0).astype(float)
    return data


def make_loader(
    dataset: FinLiteSequenceDataset,
    batch_size: int,
    shuffle: bool,
    num_workers: int,
    pin_memory: bool,
) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        drop_last=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )


def make_date_loader(
    dataset: FinLiteSequenceDataset,
    date_batch_count: int,
    shuffle: bool,
    seed: int,
    num_workers: int,
    pin_memory: bool,
) -> DataLoader:
    if date_batch_count <= 0:
        raise ValueError("date_batch_count must be positive")
    groups = dataset.grouped_sample_indices()
    if shuffle:
        rng = random.Random(seed)
        rng.shuffle(groups)
    batches: list[list[int]] = []
    for start in range(0, len(groups), date_batch_count):
        batch = [sample_idx for group in groups[start : start + date_batch_count] for sample_idx in group]
        batches.append(batch)
    return DataLoader(dataset, batch_sampler=batches, num_workers=num_workers, pin_memory=pin_memory)


def pairwise_rank_loss(
    pred_return: torch.Tensor,
    true_return: torch.Tensor,
    group_id: torch.Tensor,
    margin: float,
    temperature: float,
) -> torch.Tensor:
    losses: list[torch.Tensor] = []
    temperature = max(temperature, 1e-6)
    for current_group in torch.unique(group_id):
        mask = group_id == current_group
        if int(mask.sum()) < 2:
            continue
        pred = pred_return[mask]
        true = true_return[mask]
        true_diff = true.unsqueeze(0) - true.unsqueeze(1)
        pred_diff = pred.unsqueeze(0) - pred.unsqueeze(1)
        pair_mask = true_diff > 0
        if not bool(pair_mask.any()):
            continue
        logits = (pred_diff[pair_mask] - margin) / temperature
        losses.append(torch.nn.functional.softplus(-logits).mean())
    if not losses:
        return pred_return.new_tensor(0.0)
    return torch.stack(losses).mean()


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    direction_weight: float,
    volatility_weight: float,
    rank_weight: float,
    rank_margin: float,
    rank_temperature: float,
    grad_clip: float,
    amp_enabled: bool,
    scaler: torch.amp.GradScaler | None,
) -> float:
    model.train()
    return_loss = nn.HuberLoss()
    direction_loss = nn.BCEWithLogitsLoss()
    volatility_loss = nn.L1Loss()
    losses: list[float] = []

    for batch in loader:
        x = batch["x"].to(device)
        y_return = batch["target_return"].to(device)
        y_direction = batch["target_direction"].to(device)
        y_volatility = batch["target_volatility"].to(device)
        group_id = batch["group_id"].to(device)

        optimizer.zero_grad(set_to_none=True)
        autocast_context = (
            torch.amp.autocast(device_type="cuda", dtype=torch.float16)
            if amp_enabled
            else contextlib.nullcontext()
        )
        with autocast_context:
            output = model(x)
            loss = return_loss(output["return"], y_return)
            if direction_weight:
                loss = loss + direction_weight * direction_loss(output["direction_logit"], y_direction)
            if volatility_weight:
                loss = loss + volatility_weight * volatility_loss(output["volatility"], y_volatility)
            if rank_weight:
                loss = loss + rank_weight * pairwise_rank_loss(
                    output["return"],
                    y_return,
                    group_id,
                    margin=rank_margin,
                    temperature=rank_temperature,
                )
        if scaler is not None:
            scaler.scale(loss).backward()
            if grad_clip > 0:
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            if grad_clip > 0:
                nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()
        losses.append(float(loss.detach().cpu()))
    return float(np.mean(losses))


@torch.no_grad()
def predict(model: nn.Module, loader: DataLoader, device: torch.device) -> dict[str, np.ndarray]:
    model.eval()
    pred_returns: list[np.ndarray] = []
    pred_dirs: list[np.ndarray] = []
    pred_vols: list[np.ndarray] = []
    true_returns: list[np.ndarray] = []
    true_dirs: list[np.ndarray] = []
    true_vols: list[np.ndarray] = []

    for batch in loader:
        x = batch["x"].to(device)
        output = model(x)
        pred_returns.append(output["return"].detach().cpu().numpy())
        pred_dirs.append(torch.sigmoid(output["direction_logit"]).detach().cpu().numpy())
        pred_vols.append(output["volatility"].detach().cpu().numpy())
        true_returns.append(batch["target_return"].numpy())
        true_dirs.append(batch["target_direction"].numpy())
        true_vols.append(batch["target_volatility"].numpy())

    return {
        "pred_return": np.concatenate(pred_returns),
        "pred_direction_prob": np.concatenate(pred_dirs),
        "pred_volatility": np.concatenate(pred_vols),
        "true_return": np.concatenate(true_returns),
        "true_direction": np.concatenate(true_dirs),
        "true_volatility": np.concatenate(true_vols),
    }


def summarize_prediction(split: str, model_name: str, true: np.ndarray, pred: np.ndarray) -> dict:
    mask = pred != 0
    directional_accuracy = (
        float((np.sign(true[mask]) == np.sign(pred[mask])).mean()) if mask.any() else float("nan")
    )
    return {
        "split": split,
        "model": model_name,
        "mae": mae(true, pred),
        "rmse": rmse(true, pred),
        "directional_accuracy": directional_accuracy,
        "sample_count": int(mask.sum()),
        "avg_true_return": float(np.mean(true)),
        "avg_pred_return": float(np.mean(pred)),
    }


def mean_rank_ic(dataset: FinLiteSequenceDataset, true: np.ndarray, pred: np.ndarray) -> float:
    frame = pd.DataFrame(
        {
            "origin_date": [metadata.origin_date for metadata in dataset.metadata()],
            "true_return": true,
            "pred_return": pred,
        }
    )
    scores: list[float] = []
    for _, group in frame.groupby("origin_date", sort=False):
        if len(group) < 2:
            continue
        if group["true_return"].nunique(dropna=True) < 2 or group["pred_return"].nunique(dropna=True) < 2:
            continue
        true_rank = group["true_return"].rank(method="average")
        pred_rank = group["pred_return"].rank(method="average")
        score = true_rank.corr(pred_rank, method="pearson")
        if pd.notna(score):
            scores.append(float(score))
    return float(np.mean(scores)) if scores else float("nan")


def is_better_metric(metric_name: str, current: float, best: float) -> bool:
    if not np.isfinite(current):
        return False
    if metric_name == "val_rank_ic":
        return current > best
    return current < best


def make_direction_rows(
    dataset: FinLiteSequenceDataset,
    model_name: str,
    true: np.ndarray,
    pred: np.ndarray,
    extra: dict[str, np.ndarray] | None = None,
) -> list[dict]:
    rows: list[dict] = []
    extra = extra or {}
    for idx, (metadata, true_value, pred_value) in enumerate(zip(dataset.metadata(), true, pred, strict=True)):
        row = {
            "split": metadata.split,
            "symbol": metadata.symbol,
            "origin_date": metadata.origin_date,
            "model": model_name,
            "true_return": float(true_value),
            "pred_return": float(pred_value),
            "direction_correct": np.sign(true_value) == np.sign(pred_value) if pred_value != 0 else np.nan,
            "target_transform": extra.get("target_transform", "raw") if isinstance(extra.get("target_transform"), str) else "raw",
        }
        for key, values in extra.items():
            if isinstance(values, str):
                continue
            row[key] = float(values[idx])
        rows.append(row)
    return rows


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    device = resolve_device(args.device)
    amp_enabled = bool(args.amp and device.type == "cuda")
    scaler = torch.amp.GradScaler("cuda") if amp_enabled else None

    data = pd.read_csv(args.features)
    feature_cols = [col for col in finlite_feature_columns() if col in data.columns]
    target_return_col = f"target_return_{args.horizon}"
    target_direction_col = f"target_direction_{args.horizon}"
    target_vol_col = f"target_realized_vol_{args.horizon}"
    required = feature_cols + [target_return_col, target_direction_col, target_vol_col]
    data = data.dropna(subset=required).reset_index(drop=True)
    data = add_training_targets(data, args.horizon, args.target_transform)
    data = normalize_features(data, feature_cols, args.clip_features)

    train_dataset = FinLiteSequenceDataset(
        data,
        feature_cols,
        "train_target_return",
        "train_target_direction",
        target_vol_col,
        split="train",
        context_length=args.context_length,
    )
    val_dataset = FinLiteSequenceDataset(
        data,
        feature_cols,
        "train_target_return",
        "train_target_direction",
        target_vol_col,
        split="val",
        context_length=args.context_length,
    )
    test_dataset = FinLiteSequenceDataset(
        data,
        feature_cols,
        "train_target_return",
        "train_target_direction",
        target_vol_col,
        split="test",
        context_length=args.context_length,
    )

    if args.batch_mode == "date":
        train_loader = make_date_loader(
            train_dataset,
            date_batch_count=args.date_batch_count,
            shuffle=True,
            seed=args.seed,
            num_workers=args.num_workers,
            pin_memory=device.type == "cuda",
        )
    else:
        train_loader = make_loader(
            train_dataset,
            args.batch_size,
            shuffle=True,
            num_workers=args.num_workers,
            pin_memory=device.type == "cuda",
        )
    val_loader = make_loader(
        val_dataset,
        args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )
    test_loader = make_loader(
        test_dataset,
        args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )

    model = FinLiteTSMixer(
        input_dim=len(feature_cols),
        context_length=args.context_length,
        d_model=args.d_model,
        num_blocks=args.num_blocks,
        dropout=args.dropout,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    parameter_count = sum(param.numel() for param in model.parameters())
    print(
        f"device={device} cuda_available={torch.cuda.is_available()} cuda_name={cuda_name(device)!r} "
        f"amp={amp_enabled} train_samples={len(train_dataset)} val_samples={len(val_dataset)} "
        f"test_samples={len(test_dataset)} input_dim={len(feature_cols)} parameters={parameter_count}"
    )

    best_state = copy.deepcopy(model.state_dict())
    best_val_mae = float("inf")
    best_val_rank_ic = float("-inf")
    best_selection_score = float("-inf") if args.selection_metric == "val_rank_ic" else float("inf")
    best_epoch = 0
    patience_left = args.patience
    log_rows: list[dict] = []

    for epoch in range(1, args.epochs + 1):
        train_loss = train_one_epoch(
            model,
            train_loader,
            optimizer,
            device,
            args.direction_weight,
            args.volatility_weight,
            args.rank_weight,
            args.rank_margin,
            args.rank_temperature,
            args.grad_clip,
            amp_enabled,
            scaler,
        )
        val_pred = predict(model, val_loader, device)
        val_mae = mae(val_pred["true_return"], val_pred["pred_return"])
        val_rmse = rmse(val_pred["true_return"], val_pred["pred_return"])
        val_rank_ic = mean_rank_ic(val_dataset, val_pred["true_return"], val_pred["pred_return"])
        log_rows.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "val_mae": val_mae,
                "val_rmse": val_rmse,
                "val_rank_ic": val_rank_ic,
            }
        )
        print(
            f"epoch={epoch:03d} train_loss={train_loss:.6f} "
            f"val_mae={val_mae:.6f} val_rmse={val_rmse:.6f} val_rank_ic={val_rank_ic:.6f}"
        )

        current_selection_score = val_rank_ic if args.selection_metric == "val_rank_ic" else val_mae
        if is_better_metric(args.selection_metric, current_selection_score, best_selection_score):
            best_selection_score = current_selection_score
            best_val_mae = val_mae
            best_val_rank_ic = val_rank_ic
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            patience_left = args.patience
        else:
            patience_left -= 1
            if patience_left <= 0:
                break

    model.load_state_dict(best_state)
    test_pred = predict(model, test_loader, device)

    train_val_true = np.concatenate([train_dataset.target_returns(), val_dataset.target_returns()])
    zero_pred = np.zeros_like(test_pred["true_return"])
    mean_pred = np.full_like(test_pred["true_return"], float(np.mean(train_val_true)))

    model_name = args.model_name
    summary_rows = [
        {
            **summarize_prediction("test", model_name, test_pred["true_return"], test_pred["pred_return"]),
            "best_epoch": best_epoch,
            "best_val_mae": best_val_mae,
            "best_val_rank_ic": best_val_rank_ic,
            "selection_metric": args.selection_metric,
            "context_length": args.context_length,
            "target_transform": args.target_transform,
            "device": str(device),
            "cuda_name": cuda_name(device),
            "amp": amp_enabled,
            "d_model": args.d_model,
            "num_blocks": args.num_blocks,
            "rank_weight": args.rank_weight,
            "batch_mode": args.batch_mode,
        },
        {
            **summarize_prediction("test", "zero_return", test_pred["true_return"], zero_pred),
            "best_epoch": np.nan,
            "best_val_mae": np.nan,
            "best_val_rank_ic": np.nan,
            "selection_metric": args.selection_metric,
            "context_length": args.context_length,
            "target_transform": args.target_transform,
            "device": str(device),
            "cuda_name": cuda_name(device),
            "amp": amp_enabled,
            "d_model": args.d_model,
            "num_blocks": args.num_blocks,
            "rank_weight": args.rank_weight,
            "batch_mode": args.batch_mode,
        },
        {
            **summarize_prediction("test", "train_val_mean_return", test_pred["true_return"], mean_pred),
            "best_epoch": np.nan,
            "best_val_mae": np.nan,
            "best_val_rank_ic": np.nan,
            "selection_metric": args.selection_metric,
            "context_length": args.context_length,
            "target_transform": args.target_transform,
            "device": str(device),
            "cuda_name": cuda_name(device),
            "amp": amp_enabled,
            "d_model": args.d_model,
            "num_blocks": args.num_blocks,
            "rank_weight": args.rank_weight,
            "batch_mode": args.batch_mode,
        },
    ]

    direction_rows = make_direction_rows(
        test_dataset,
        model_name,
        test_pred["true_return"],
        test_pred["pred_return"],
        extra={
            "pred_direction_prob": test_pred["pred_direction_prob"],
            "true_volatility": test_pred["true_volatility"],
            "pred_volatility": test_pred["pred_volatility"],
            "target_transform": args.target_transform,
        },
    )
    direction_rows.extend(
        make_direction_rows(
            test_dataset,
            "zero_return",
            test_pred["true_return"],
            zero_pred,
            extra={"target_transform": args.target_transform},
        )
    )
    direction_rows.extend(
        make_direction_rows(
            test_dataset,
            "train_val_mean_return",
            test_pred["true_return"],
            mean_pred,
            extra={"target_transform": args.target_transform},
        )
    )

    prefix = args.output_prefix or f"finlite_tsmixer_h{args.horizon}"
    metrics_dir = PROJECT_ROOT / "results" / "metrics"
    forecasts_dir = PROJECT_ROOT / "results" / "forecasts"
    models_dir = PROJECT_ROOT / "results" / "models"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    forecasts_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)

    summary = pd.DataFrame(summary_rows).sort_values("mae")
    directions = pd.DataFrame(direction_rows)
    forecasts = directions.rename(columns={"origin_date": "timestamp", "true_return": "actual", "pred_return": "forecast"})
    forecasts = forecasts[["split", "symbol", "timestamp", "model", "actual", "forecast"]]
    train_log = pd.DataFrame(log_rows)

    summary_path = metrics_dir / f"{prefix}_summary.csv"
    directions_path = metrics_dir / f"{prefix}_directions.csv"
    forecasts_path = forecasts_dir / f"{prefix}_forecasts.csv"
    log_path = metrics_dir / f"{prefix}_train_log.csv"
    model_path = models_dir / f"{prefix}.pt"
    summary.to_csv(summary_path, index=False)
    directions.to_csv(directions_path, index=False)
    forecasts.to_csv(forecasts_path, index=False)
    train_log.to_csv(log_path, index=False)
    torch.save(
        {
            "state_dict": model.state_dict(),
            "args": vars(args),
            "feature_columns": feature_cols,
            "best_epoch": best_epoch,
            "best_val_mae": best_val_mae,
            "best_val_rank_ic": best_val_rank_ic,
            "selection_metric": args.selection_metric,
            "device": str(device),
            "cuda_name": cuda_name(device),
            "amp": amp_enabled,
            "parameter_count": parameter_count,
        },
        model_path,
    )

    print(summary.to_string(index=False))
    print(f"Saved summary: {summary_path}")
    print(f"Saved directions: {directions_path}")
    print(f"Saved model: {model_path}")


if __name__ == "__main__":
    main()
