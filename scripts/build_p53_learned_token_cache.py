from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(PROJECT_ROOT / ".cache" / "matplotlib"))

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from train_p52_kronos_style_token_lm import load_ohlcv
from train_p53_learned_token_lm import LearnedTokenLMDataset, load_learned_tokenizer, resolve_device, tokenize_batch


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build P53 cached learned tokens for faster LM/adapter training.")
    parser.add_argument("--ohlcv-data", default=str(PROJECT_ROOT / "data" / "processed" / "baostock_all_a_daily_ohlcv.csv"))
    parser.add_argument("--tokenizer-checkpoint", required=True)
    parser.add_argument("--output-prefix", default="p53_learned_token_cache")
    parser.add_argument("--cache-dir", default=str(PROJECT_ROOT / "data" / "processed" / "p53_token_cache"))
    parser.add_argument("--sample-size", default="300")
    parser.add_argument("--min-history-days", type=int, default=720)
    parser.add_argument("--start-date", default="2016-01-01")
    parser.add_argument("--train-end", default="2021-12-31")
    parser.add_argument("--val-end", default="2023-12-31")
    parser.add_argument("--context-length", type=int, default=60)
    parser.add_argument("--prediction-length", type=int, default=30)
    parser.add_argument("--horizons", type=int, nargs="+", default=[1, 5, 20, 30])
    parser.add_argument("--clip", type=float, default=5.0)
    parser.add_argument("--max-train-samples", type=int, default=120000)
    parser.add_argument("--max-val-samples", type=int, default=30000)
    parser.add_argument("--max-test-samples", type=int, default=30000)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--compress", action="store_true")
    parser.add_argument("--splits", nargs="+", default=["train", "val", "test"], choices=["train", "val", "test"])
    return parser.parse_args()


def make_loader(dataset: LearnedTokenLMDataset, args: argparse.Namespace, device: torch.device) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )


def true_returns_for_indices(dataset: LearnedTokenLMDataset, start: int, end: int, horizons: list[int]) -> np.ndarray:
    out = np.full((end - start, len(horizons)), np.nan, dtype=np.float32)
    for local_idx, idx in enumerate(range(start, end)):
        sample = dataset.samples[idx]
        frame = dataset.frames[sample.symbol]
        close = (
            frame.iloc[sample.start_idx : sample.start_idx + dataset.window_length][["close"]]
            .to_numpy(dtype=np.float64)
            .reshape(-1)
        )
        context_idx = dataset.context_length - 1
        current_close = close[context_idx]
        for horizon_idx, horizon in enumerate(horizons):
            future_idx = context_idx + int(horizon)
            if future_idx < len(close) and current_close > 0 and close[future_idx] > 0:
                out[local_idx, horizon_idx] = float(np.log(close[future_idx]) - np.log(current_close))
    return out


def write_split_cache(
    split: str,
    dataset: LearnedTokenLMDataset,
    tokenizer: torch.nn.Module,
    args: argparse.Namespace,
    device: torch.device,
    cache_dir: Path,
) -> dict[str, object]:
    loader = make_loader(dataset, args, device)
    horizons = [int(horizon) for horizon in args.horizons]
    s1_chunks: list[np.ndarray] = []
    s2_chunks: list[np.ndarray] = []
    stamp_chunks: list[np.ndarray] = []
    close_z_chunks: list[np.ndarray] = []
    return_chunks: list[np.ndarray] = []
    symbols: list[str] = []
    dates: list[str] = []
    sample_cursor = 0

    for batch in loader:
        batch_size = int(batch["x"].shape[0])
        x = batch["x"].to(device)
        with torch.no_grad():
            s1, s2 = tokenize_batch(tokenizer, x)
        s1_chunks.append(s1.cpu().numpy().astype(np.uint16))
        s2_chunks.append(s2.cpu().numpy().astype(np.uint16))
        stamp_chunks.append(batch["stamp"].numpy().astype(np.uint8))
        close_z_chunks.append(batch["current_close_z"].numpy().astype(np.float32))
        return_chunks.append(true_returns_for_indices(dataset, sample_cursor, sample_cursor + batch_size, horizons))
        symbols.extend(str(value) for value in batch["symbol"])
        dates.extend(str(value) for value in batch["origin_date"])
        sample_cursor += batch_size

    s1_array = np.concatenate(s1_chunks, axis=0)
    s2_array = np.concatenate(s2_chunks, axis=0)
    stamp_array = np.concatenate(stamp_chunks, axis=0)
    close_z_array = np.concatenate(close_z_chunks, axis=0)
    returns_array = np.concatenate(return_chunks, axis=0)
    cache_path = cache_dir / f"{args.output_prefix}_{split}.npz"
    save_fn = np.savez_compressed if args.compress else np.savez
    save_fn(
        cache_path,
        s1=s1_array,
        s2=s2_array,
        stamp=stamp_array,
        current_close_z=close_z_array,
        true_returns=returns_array,
        origin_date=np.asarray(dates, dtype="U16"),
        symbol=np.asarray(symbols, dtype="U32"),
        horizons=np.asarray(horizons, dtype=np.int16),
        context_length=np.asarray([args.context_length], dtype=np.int16),
        prediction_length=np.asarray([args.prediction_length], dtype=np.int16),
    )
    size_mb = cache_path.stat().st_size / (1024 * 1024)
    return {
        "split": split,
        "path": str(cache_path),
        "sample_count": int(len(dataset)),
        "window_length": int(s1_array.shape[1]),
        "s1_used_codes": int(np.unique(s1_array).size),
        "s2_used_codes": int(np.unique(s2_array).size),
        "return_nan_rate": float(np.isnan(returns_array).mean()),
        "size_mb": float(size_mb),
    }


def write_report(path: Path, args: argparse.Namespace, rows: list[dict[str, object]]) -> None:
    lines = [
        "# P53 Learned Token Cache",
        "",
        "This cache precomputes learned s1/s2 K-line tokens so later P53 LM/adapter runs do not need to execute the tokenizer online for every batch.",
        "",
        f"- tokenizer_checkpoint: `{args.tokenizer_checkpoint}`",
        f"- output_prefix: `{args.output_prefix}`",
        f"- horizons: {args.horizons}",
        f"- context_length: {args.context_length}",
        f"- prediction_length: {args.prediction_length}",
        f"- sample_size: {args.sample_size}",
        "",
        "| split | samples | window | s1 used | s2 used | return NaN rate | size MB |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            "| {split} | {sample_count} | {window_length} | {s1_used_codes} | {s2_used_codes} | {return_nan_rate:.6f} | {size_mb:.2f} |".format(
                **row
            )
        )
    lines.extend(
        [
            "",
            "Next step:",
            "- Train a cached-token LM or horizon-conditioned adapter directly from these cache files.",
            "- Keep large cache files on SSH; sync only metrics/reports locally unless explicitly needed.",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    device = resolve_device(args.device)
    data = load_ohlcv(Path(args.ohlcv_data), args)
    tokenizer, token_args = load_learned_tokenizer(Path(args.tokenizer_checkpoint), device)
    cache_dir = Path(args.cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    metrics_dir = PROJECT_ROOT / "results" / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, object]] = []
    for split in args.splits:
        dataset = LearnedTokenLMDataset(data, split, args)
        row = write_split_cache(split, dataset, tokenizer, args, device, cache_dir)
        rows.append(row)
        print(
            f"cached split={split} samples={row['sample_count']} "
            f"s1_used={row['s1_used_codes']} s2_used={row['s2_used_codes']} path={row['path']}"
        )

    summary = pd.DataFrame(rows)
    summary_path = metrics_dir / f"{args.output_prefix}_summary.csv"
    report_path = metrics_dir / f"{args.output_prefix}_report.md"
    meta_path = cache_dir / f"{args.output_prefix}_meta.json"
    summary.to_csv(summary_path, index=False)
    write_report(report_path, args, rows)
    meta_path.write_text(
        json.dumps(
            {
                "args": vars(args),
                "tokenizer_args": token_args,
                "splits": rows,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"wrote {summary_path}")
    print(f"wrote {report_path}")
    print(f"wrote {meta_path}")


if __name__ == "__main__":
    main()
