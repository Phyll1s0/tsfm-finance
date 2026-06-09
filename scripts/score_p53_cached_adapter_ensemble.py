from __future__ import annotations

import argparse
import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(PROJECT_ROOT / ".cache" / "matplotlib"))

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from train_p53_cached_horizon_adapter import CachedHorizonAdapter, TokenCacheDataset, rankic_by_date
from train_p53_learned_token_lm import resolve_device


SCORE_WEIGHTS = {1: 0.25, 5: 0.50, 20: 2.00, 30: 2.50}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Score and ensemble P53 cached horizon adapter checkpoints.")
    parser.add_argument("--cache-dir", default=str(PROJECT_ROOT / "data" / "processed" / "p53_token_cache"))
    parser.add_argument("--cache-prefix", required=True)
    parser.add_argument("--checkpoint-prefixes", nargs="+", required=True)
    parser.add_argument("--output-prefix", required=True)
    parser.add_argument("--splits", nargs="+", default=["val", "test"])
    parser.add_argument("--batch-size", type=int, default=2048)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--num-workers", type=int, default=0)
    return parser.parse_args()


def weighted(values: dict[int, float]) -> float:
    total_weight = sum(SCORE_WEIGHTS[horizon] for horizon in values)
    return sum(values[horizon] * SCORE_WEIGHTS[horizon] for horizon in values) / total_weight


def build_model(checkpoint: dict[str, object], dataset: TokenCacheDataset, device: torch.device) -> CachedHorizonAdapter:
    ckpt_args = checkpoint["args"]
    if not isinstance(ckpt_args, dict):
        raise TypeError("checkpoint args must be a dict")
    s1_vocab_size = int(dataset.s1.max() + 1)
    s2_vocab_size = int(dataset.s2.max() + 1)
    horizons = dataset.horizons
    model = CachedHorizonAdapter(
        s1_vocab_size=max(s1_vocab_size, 64),
        s2_vocab_size=max(s2_vocab_size, 128),
        horizon_count=len(horizons),
        d_model=int(ckpt_args.get("d_model", 96)),
        num_layers=int(ckpt_args.get("num_layers", 2)),
        num_heads=int(ckpt_args.get("num_heads", 4)),
        dropout=float(ckpt_args.get("dropout", 0.1)),
        max_context=int(ckpt_args.get("context_length", 60)),
    ).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    return model


@torch.no_grad()
def predict_checkpoint(
    checkpoint_prefix: str,
    dataset: TokenCacheDataset,
    loader: DataLoader,
    device: torch.device,
) -> np.ndarray:
    checkpoint_path = PROJECT_ROOT / "results" / "models" / f"{checkpoint_prefix}.pt"
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model = build_model(checkpoint, dataset, device)
    ckpt_args = checkpoint["args"]
    return_scale = float(ckpt_args.get("return_scale", 100.0)) if isinstance(ckpt_args, dict) else 100.0
    chunks: list[np.ndarray] = []
    for batch in loader:
        s1 = batch["s1"].to(device)
        s2 = batch["s2"].to(device)
        stamp = batch["stamp"].to(device)
        pred_scaled, _ = model(s1, s2, stamp)
        chunks.append((pred_scaled / return_scale).detach().cpu().numpy())
    return np.concatenate(chunks, axis=0)


def base_frame(dataset: TokenCacheDataset, split: str) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    horizons = dataset.horizons.tolist()
    for row_idx in range(len(dataset)):
        for horizon_idx, horizon in enumerate(horizons):
            rows.append(
                {
                    "split": split,
                    "row_idx": row_idx,
                    "symbol": str(dataset.symbol[row_idx]),
                    "origin_date": str(dataset.origin_date[row_idx]),
                    "horizon": int(horizon),
                    "true_return": float(dataset.returns[row_idx, horizon_idx]),
                }
            )
    return pd.DataFrame(rows)


def add_predictions(frame: pd.DataFrame, predictions: dict[str, np.ndarray], horizons: np.ndarray) -> pd.DataFrame:
    out = frame.copy()
    horizon_to_idx = {int(horizon): idx for idx, horizon in enumerate(horizons.tolist())}
    row_indices = out["row_idx"].to_numpy(dtype=np.int64)
    horizon_indices = out["horizon"].map(horizon_to_idx).to_numpy(dtype=np.int64)
    for name, pred in predictions.items():
        out[f"pred_{name}"] = pred[row_indices, horizon_indices]
    pred_cols = [f"pred_{name}" for name in predictions]
    out["pred_raw_mean"] = out[pred_cols].mean(axis=1)
    rank_cols: list[str] = []
    for col in pred_cols:
        rank_col = f"{col}_date_rank"
        out[rank_col] = out.groupby(["origin_date", "horizon"], sort=False)[col].rank(method="average", pct=True) - 0.5
        rank_cols.append(rank_col)
    out["pred_rank_mean"] = out[rank_cols].mean(axis=1)
    return out


def summarize(frame: pd.DataFrame, branch: str, pred_col: str, split: str) -> tuple[dict[str, object], pd.DataFrame]:
    rows = frame[["split", "symbol", "origin_date", "horizon", "true_return"]].copy()
    rows["pred_return"] = frame[pred_col].astype(float)
    rankic = rankic_by_date(rows.to_dict("records"))
    rankic["split"] = split
    values: dict[int, float] = {}
    for horizon in sorted(frame["horizon"].unique()):
        horizon_rankic = rankic[rankic["horizon"] == horizon]
        values[int(horizon)] = float(horizon_rankic["rankic"].mean()) if not horizon_rankic.empty else float("nan")
    row: dict[str, object] = {
        "split": split,
        "branch": branch,
        "rankic_weighted": weighted(values),
        "rankic_macro": float(np.nanmean(list(values.values()))),
    }
    for horizon, value in values.items():
        row[f"h{horizon}_rankic_mean"] = value
        row[f"h{horizon}_rankic_dates"] = int((rankic["horizon"] == horizon).sum()) if not rankic.empty else 0
    return row, rankic


def score_split(args: argparse.Namespace, split: str, device: torch.device) -> tuple[pd.DataFrame, pd.DataFrame]:
    dataset = TokenCacheDataset(Path(args.cache_dir) / f"{args.cache_prefix}_{split}.npz", context_length=60)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )
    predictions: dict[str, np.ndarray] = {}
    for checkpoint_prefix in args.checkpoint_prefixes:
        short_name = checkpoint_prefix.replace("p53_all_a_1000_adapted_cached_horizon_adapter_", "")
        short_name = short_name.replace("_cuda", "").replace("p53_all_a_1000_adapted_cached_horizon_adapter", "seed7")
        predictions[short_name] = predict_checkpoint(checkpoint_prefix, dataset, loader, device)
    frame = add_predictions(base_frame(dataset, split), predictions, dataset.horizons)
    summary_rows: list[dict[str, object]] = []
    rankic_frames: list[pd.DataFrame] = []
    for name in predictions:
        row, rankic = summarize(frame, name, f"pred_{name}", split)
        summary_rows.append(row)
        rankic["branch"] = name
        rankic_frames.append(rankic)
    for branch, col in [("raw_mean_ensemble", "pred_raw_mean"), ("rank_mean_ensemble", "pred_rank_mean")]:
        row, rankic = summarize(frame, branch, col, split)
        summary_rows.append(row)
        rankic["branch"] = branch
        rankic_frames.append(rankic)
    return pd.DataFrame(summary_rows), pd.concat(rankic_frames, ignore_index=True)


def write_report(path: Path, summary: pd.DataFrame, checkpoint_prefixes: list[str]) -> None:
    test = summary[summary["split"] == "test"].copy()
    lines = [
        "# P53.13.7 Adapted 1000 Multi-Seed Ensemble",
        "",
        "This report scores multiple adapted 1000-pool cached horizon adapter checkpoints on the same token cache and builds two seed ensembles.",
        "",
        "Checkpoints:",
        "",
    ]
    for prefix in checkpoint_prefixes:
        lines.append(f"- `{prefix}`")
    lines.extend(
        [
            "",
            "## Test Results",
            "",
            "| branch | h1 | h5 | h20 | h30 | weighted | macro |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for row in test.to_dict("records"):
        lines.append(
            "| {branch} | {h1:.6f} | {h5:.6f} | {h20:.6f} | {h30:.6f} | {weighted:.6f} | {macro:.6f} |".format(
                branch=row["branch"],
                h1=row.get("h1_rankic_mean", float("nan")),
                h5=row.get("h5_rankic_mean", float("nan")),
                h20=row.get("h20_rankic_mean", float("nan")),
                h30=row.get("h30_rankic_mean", float("nan")),
                weighted=row["rankic_weighted"],
                macro=row["rankic_macro"],
            )
        )
    lines.extend(
        [
            "",
            "Interpretation:",
            "- `raw_mean_ensemble` averages predicted returns.",
            "- `rank_mean_ensemble` ranks each seed within the same date and horizon, then averages centered ranks.",
            "- The rank ensemble is the preferred financial ranking ensemble because it removes per-seed score scale differences.",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    device = resolve_device(args.device)
    all_summary: list[pd.DataFrame] = []
    all_rankic: list[pd.DataFrame] = []
    for split in args.splits:
        summary, rankic = score_split(args, split, device)
        all_summary.append(summary)
        all_rankic.append(rankic)
    summary = pd.concat(all_summary, ignore_index=True)
    rankic = pd.concat(all_rankic, ignore_index=True)
    metrics_dir = PROJECT_ROOT / "results" / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    summary_path = metrics_dir / f"{args.output_prefix}_summary.csv"
    rankic_path = metrics_dir / f"{args.output_prefix}_rankic_by_date.csv"
    report_path = metrics_dir / f"{args.output_prefix}_report.md"
    summary.to_csv(summary_path, index=False)
    rankic.to_csv(rankic_path, index=False)
    write_report(report_path, summary, args.checkpoint_prefixes)
    print(f"device={device}")
    print(f"wrote {summary_path}")
    print(f"wrote {rankic_path}")
    print(f"wrote {report_path}")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
