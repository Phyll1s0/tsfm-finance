from __future__ import annotations

import argparse
import contextlib
import copy
import os
import random
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(PROJECT_ROOT / ".cache" / "matplotlib"))

SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader

from tsfm_finance.data.features import finlite_feature_columns
from tsfm_finance.models.finlite import FinancialPatchTransformer
from tsfm_finance.utils.torch_backend import format_torch_backend_summary

from train_p51_financial_patch_transformer import (
    MultiHorizonSequenceDataset,
    MultiHorizonSequenceStore,
    add_training_targets,
    build_or_load_features,
    normalize_features,
    resolve_device,
    set_seed,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="P56.4b dedicated volatility Patch Transformer trained with realized-volatility objective."
    )
    parser.add_argument(
        "--features",
        default=str(PROJECT_ROOT / "data" / "processed" / "p51_all_a_300_features_h5_h20_h30.csv"),
    )
    parser.add_argument("--ohlcv-data", default="")
    parser.add_argument("--manifest", default=str(PROJECT_ROOT / "configs" / "baostock_all_a_universe.csv"))
    parser.add_argument("--feature-output", default="")
    parser.add_argument("--sample-size", default="300")
    parser.add_argument("--min-history-days", type=int, default=720)
    parser.add_argument("--start-date", default="2016-01-01")
    parser.add_argument("--train-end", default="2021-12-31")
    parser.add_argument("--val-end", default="2023-12-31")
    parser.add_argument("--horizons", type=int, nargs="+", default=[5, 20, 30])
    parser.add_argument(
        "--target-transform",
        choices=["raw", "cross_sectional_demean", "cross_sectional_zscore"],
        default="cross_sectional_zscore",
    )
    parser.add_argument("--context-length", type=int, default=60)
    parser.add_argument("--patch-length", type=int, default=5)
    parser.add_argument("--patch-stride", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--lr", type=float, default=8e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--d-model", type=int, default=128)
    parser.add_argument("--num-layers", type=int, default=4)
    parser.add_argument("--num-heads", type=int, default=4)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--head-hidden", type=int, default=128)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--patience", type=int, default=6)
    parser.add_argument("--clip-features", type=float, default=8.0)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--model-name", default="p56_volatility_patch_transformer")
    parser.add_argument("--output-prefix", default="p56b_p51_all_a_300_volonly_patch_transformer_cuda")
    return parser.parse_args()


def make_loader(
    dataset: MultiHorizonSequenceDataset,
    args: argparse.Namespace,
    shuffle: bool,
    device: torch.device,
) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=shuffle,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )


def r2_score_np(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    valid = np.isfinite(y_true) & np.isfinite(y_pred)
    if valid.sum() < 2:
        return float("nan")
    true = y_true[valid]
    pred = y_pred[valid]
    denom = float(np.sum((true - true.mean()) ** 2))
    if denom <= 0:
        return float("nan")
    return float(1.0 - np.sum((true - pred) ** 2) / denom)


def spearman_np(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    frame = pd.DataFrame({"true": y_true, "pred": y_pred}).replace([np.inf, -np.inf], np.nan).dropna()
    if len(frame) < 2 or frame["true"].nunique() < 2 or frame["pred"].nunique() < 2:
        return float("nan")
    return float(frame["true"].rank(method="average").corr(frame["pred"].rank(method="average")))


def prepare_data(args: argparse.Namespace) -> tuple[pd.DataFrame, list[str]]:
    data = build_or_load_features(args)
    feature_cols = [col for col in finlite_feature_columns() if col in data.columns]
    required_cols = feature_cols + [
        item
        for horizon in args.horizons
        for item in (
            f"target_return_{horizon}",
            f"target_direction_{horizon}",
            f"target_realized_vol_{horizon}",
        )
    ]
    data = data.dropna(subset=required_cols).reset_index(drop=True)
    data = add_training_targets(data, args.horizons, args.target_transform)
    data = normalize_features(data, feature_cols, args.clip_features)
    return data, feature_cols


def build_datasets(
    data: pd.DataFrame,
    feature_cols: list[str],
    args: argparse.Namespace,
) -> tuple[MultiHorizonSequenceDataset, MultiHorizonSequenceDataset, MultiHorizonSequenceDataset]:
    store = MultiHorizonSequenceStore(
        data,
        feature_cols,
        args.horizons,
        context_length=args.context_length,
        return_bins=0,
    )
    return (
        MultiHorizonSequenceDataset(store, split="train"),
        MultiHorizonSequenceDataset(store, split="val"),
        MultiHorizonSequenceDataset(store, split="test"),
    )


def volatility_mae(pred: np.ndarray, true: np.ndarray) -> float:
    valid = np.isfinite(pred) & np.isfinite(true)
    return float(np.mean(np.abs(pred[valid] - true[valid]))) if valid.any() else float("nan")


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    args: argparse.Namespace,
    amp_enabled: bool,
    scaler: torch.amp.GradScaler | None,
) -> float:
    model.train()
    criterion = nn.L1Loss()
    losses: list[float] = []
    for batch in loader:
        x = batch["x"].to(device)
        y_vol = batch["target_volatility_path"].to(device)
        optimizer.zero_grad(set_to_none=True)
        autocast_context = (
            torch.amp.autocast(device_type="cuda", dtype=torch.float16)
            if amp_enabled
            else contextlib.nullcontext()
        )
        with autocast_context:
            output = model(x)
            loss = criterion(output["volatility_path"], y_vol)
        if scaler is not None:
            scaler.scale(loss).backward()
            if args.grad_clip > 0:
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            if args.grad_clip > 0:
                nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            optimizer.step()
        losses.append(float(loss.detach().cpu()))
    return float(np.mean(losses))


@torch.no_grad()
def predict(model: nn.Module, loader: DataLoader, device: torch.device) -> dict[str, np.ndarray]:
    model.eval()
    pred_vols: list[np.ndarray] = []
    true_vols: list[np.ndarray] = []
    raw_returns: list[np.ndarray] = []
    for batch in loader:
        x = batch["x"].to(device)
        output = model(x)
        pred_vols.append(output["volatility_path"].detach().cpu().numpy())
        true_vols.append(batch["target_volatility_path"].numpy())
        raw_returns.append(batch["raw_target_path"].numpy())
    return {
        "pred_volatility_path": np.concatenate(pred_vols),
        "target_volatility_path": np.concatenate(true_vols),
        "raw_target_path": np.concatenate(raw_returns),
    }


def summarize_split(
    split: str,
    model_name: str,
    dataset: MultiHorizonSequenceDataset,
    horizons: list[int],
    pred: dict[str, np.ndarray],
) -> list[dict[str, object]]:
    metadata = dataset.metadata()
    rows: list[dict[str, object]] = []
    for horizon_idx, horizon in enumerate(horizons):
        y_true = pred["target_volatility_path"][:, horizon_idx]
        y_pred = pred["pred_volatility_path"][:, horizon_idx]
        valid = np.isfinite(y_true) & np.isfinite(y_pred)
        date_rows: list[dict[str, object]] = []
        frame = pd.DataFrame(
            {
                "origin_date": [item.origin_date for item in metadata],
                "true_volatility": y_true,
                "pred_volatility": y_pred,
            }
        ).replace([np.inf, -np.inf], np.nan).dropna()
        for origin_date, group in frame.groupby("origin_date", sort=False):
            if len(group) < 2:
                continue
            date_rows.append(
                {
                    "origin_date": origin_date,
                    "date_mae": float(np.mean(np.abs(group["true_volatility"] - group["pred_volatility"]))),
                    "date_spearman": spearman_np(
                        group["true_volatility"].to_numpy(dtype=float),
                        group["pred_volatility"].to_numpy(dtype=float),
                    ),
                }
            )
        by_date = pd.DataFrame(date_rows)
        rows.append(
            {
                "split": split,
                "model": model_name,
                "horizon": int(horizon),
                "volatility_mae": volatility_mae(y_pred, y_true),
                "volatility_rmse": float(np.sqrt(np.mean((y_true[valid] - y_pred[valid]) ** 2))) if valid.any() else float("nan"),
                "volatility_r2": r2_score_np(y_true, y_pred),
                "volatility_spearman": spearman_np(y_true, y_pred),
                "date_mean_mae": float(by_date["date_mae"].mean()) if not by_date.empty else float("nan"),
                "date_mean_spearman": float(by_date["date_spearman"].mean()) if not by_date.empty else float("nan"),
                "date_count": int(len(by_date)),
                "sample_count": int(valid.sum()),
            }
        )
    return rows


def make_direction_rows(
    split: str,
    model_name: str,
    dataset: MultiHorizonSequenceDataset,
    horizons: list[int],
    pred: dict[str, np.ndarray],
) -> list[dict[str, object]]:
    metadata = dataset.metadata()
    rows: list[dict[str, object]] = []
    for idx, meta in enumerate(metadata):
        for horizon_idx, horizon in enumerate(horizons):
            rows.append(
                {
                    "split": split,
                    "symbol": meta.symbol,
                    "origin_date": meta.origin_date,
                    "model": model_name,
                    "horizon": int(horizon),
                    "true_return": float(pred["raw_target_path"][idx, horizon_idx]),
                    "true_volatility": float(pred["target_volatility_path"][idx, horizon_idx]),
                    "pred_volatility": float(pred["pred_volatility_path"][idx, horizon_idx]),
                }
            )
    return rows


def write_report(path: Path, summary: pd.DataFrame, args: argparse.Namespace, parameter_count: int, best_epoch: int) -> None:
    test = summary[summary["split"] == "test"].sort_values("horizon")
    lines = [
        "# P56.4b Dedicated Volatility Patch Transformer",
        "",
        "This model is trained with a realized-volatility-only objective and selected by validation volatility MAE.",
        "",
        f"- horizons: {args.horizons}",
        f"- context_length: {args.context_length}",
        f"- patch: length={args.patch_length}, stride={args.patch_stride}",
        f"- Transformer: d_model={args.d_model}, layers={args.num_layers}, heads={args.num_heads}",
        f"- parameters: {parameter_count}",
        f"- best_epoch: {best_epoch}",
        "",
        "## Test Metrics",
        "",
        "| horizon | MAE | RMSE | R2 | Spearman | date MAE | date Spearman | samples | dates |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in test.to_dict("records"):
        lines.append(
            "| {horizon} | {mae:.6f} | {rmse:.6f} | {r2:.6f} | {spearman:.6f} | {date_mae:.6f} | {date_spearman:.6f} | {samples} | {dates} |".format(
                horizon=int(row["horizon"]),
                mae=float(row["volatility_mae"]),
                rmse=float(row["volatility_rmse"]),
                r2=float(row["volatility_r2"]),
                spearman=float(row["volatility_spearman"]),
                date_mae=float(row["date_mean_mae"]),
                date_spearman=float(row["date_mean_spearman"]),
                samples=int(row["sample_count"]),
                dates=int(row["date_count"]),
            )
        )
    lines.extend(
        [
            "",
            "Interpretation:",
            "- This is the dedicated Transformer counterpart to the P56.4 Ridge volatility benchmark.",
            "- If it still loses to Ridge, the result should be reported as a negative result: daily realized volatility may be easier for linear K-line features than for the current small Transformer.",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    args.horizons = [int(horizon) for horizon in args.horizons]
    set_seed(args.seed)
    device = resolve_device(args.device)
    amp_enabled = bool(args.amp and device.type == "cuda")
    scaler = torch.amp.GradScaler("cuda") if amp_enabled else None
    print(format_torch_backend_summary(device))

    data, feature_cols = prepare_data(args)
    train_dataset, val_dataset, test_dataset = build_datasets(data, feature_cols, args)
    train_loader = make_loader(train_dataset, args, shuffle=True, device=device)
    val_loader = make_loader(val_dataset, args, shuffle=False, device=device)
    test_loader = make_loader(test_dataset, args, shuffle=False, device=device)

    model = FinancialPatchTransformer(
        input_dim=len(feature_cols),
        context_length=args.context_length,
        horizon_count=len(args.horizons),
        patch_length=args.patch_length,
        patch_stride=args.patch_stride,
        d_model=args.d_model,
        num_layers=args.num_layers,
        num_heads=args.num_heads,
        dropout=args.dropout,
        head_hidden=args.head_hidden,
        return_bins=0,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    parameter_count = sum(param.numel() for param in model.parameters())
    print(
        f"device={device} train_samples={len(train_dataset)} val_samples={len(val_dataset)} "
        f"test_samples={len(test_dataset)} input_dim={len(feature_cols)} parameters={parameter_count}"
    )

    best_state = copy.deepcopy(model.state_dict())
    best_epoch = 0
    best_val_mae = float("inf")
    patience_left = args.patience
    train_log: list[dict[str, object]] = []

    for epoch in range(1, args.epochs + 1):
        train_loss = train_one_epoch(model, train_loader, optimizer, device, args, amp_enabled, scaler)
        val_pred = predict(model, val_loader, device)
        val_mae = volatility_mae(val_pred["pred_volatility_path"], val_pred["target_volatility_path"])
        train_log.append({"epoch": int(epoch), "train_loss": train_loss, "val_volatility_mae": val_mae})
        print(f"epoch={epoch:03d} train_loss={train_loss:.6f} val_volatility_mae={val_mae:.6f}")
        if np.isfinite(val_mae) and val_mae < best_val_mae:
            best_val_mae = val_mae
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            patience_left = args.patience
        else:
            patience_left -= 1
            if patience_left <= 0:
                break

    model.load_state_dict(best_state)
    split_outputs = {
        "val": (val_dataset, predict(model, val_loader, device)),
        "test": (test_dataset, predict(model, test_loader, device)),
    }
    summary_rows: list[dict[str, object]] = []
    direction_rows: list[dict[str, object]] = []
    for split, (dataset, pred) in split_outputs.items():
        summary_rows.extend(summarize_split(split, args.model_name, dataset, args.horizons, pred))
        direction_rows.extend(make_direction_rows(split, args.model_name, dataset, args.horizons, pred))

    metrics_dir = PROJECT_ROOT / "results" / "metrics"
    models_dir = PROJECT_ROOT / "results" / "models"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)
    prefix = args.output_prefix
    summary = pd.DataFrame(summary_rows)
    summary_path = metrics_dir / f"{prefix}_summary.csv"
    directions_path = metrics_dir / f"{prefix}_directions.csv"
    train_log_path = metrics_dir / f"{prefix}_train_log.csv"
    report_path = metrics_dir / f"{prefix}_report.md"
    model_path = models_dir / f"{prefix}.pt"

    summary.to_csv(summary_path, index=False)
    pd.DataFrame(direction_rows).to_csv(directions_path, index=False)
    pd.DataFrame(train_log).to_csv(train_log_path, index=False)
    torch.save(
        {
            "model_state": model.state_dict(),
            "model_name": args.model_name,
            "feature_columns": feature_cols,
            "horizons": args.horizons,
            "args": vars(args),
            "parameter_count": parameter_count,
            "best_epoch": best_epoch,
            "best_val_mae": best_val_mae,
        },
        model_path,
    )
    write_report(report_path, summary, args, parameter_count, best_epoch)
    print(f"wrote {summary_path}")
    print(f"wrote {directions_path}")
    print(f"wrote {report_path}")
    print(f"wrote {model_path}")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
