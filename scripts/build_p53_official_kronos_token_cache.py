from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(PROJECT_ROOT / ".cache" / "matplotlib"))
os.environ.setdefault("HF_HOME", str(PROJECT_ROOT / ".cache" / "huggingface"))
os.environ.setdefault("HF_HUB_CACHE", str(PROJECT_ROOT / ".cache" / "huggingface" / "transformers"))

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from build_p53_learned_token_cache import true_returns_for_indices
from train_p52_kronos_style_token_lm import load_ohlcv
from train_p53_learned_token_lm import LearnedTokenLMDataset, resolve_device


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="P53.5 official Kronos tokenizer cache builder for the same cached adapter protocol."
    )
    parser.add_argument("--ohlcv-data", default=str(PROJECT_ROOT / "data" / "processed" / "baostock_all_a_daily_ohlcv.csv"))
    parser.add_argument("--kronos-repo", default=str(PROJECT_ROOT / "external" / "Kronos"))
    parser.add_argument("--tokenizer", default="NeoQuasar/Kronos-Tokenizer-2k")
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--output-prefix", default="p53_all_a_300_official_kronos_token_cache")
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
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--compress", action="store_true")
    return parser.parse_args()


def load_official_tokenizer(args: argparse.Namespace, device: torch.device) -> torch.nn.Module:
    kronos_repo = Path(args.kronos_repo).resolve()
    if not kronos_repo.exists():
        raise FileNotFoundError(f"Kronos repo not found: {kronos_repo}")
    if str(kronos_repo) not in sys.path:
        sys.path.insert(0, str(kronos_repo))
    try:
        from model import KronosTokenizer
    except ImportError as exc:
        raise ImportError("Could not import KronosTokenizer from official Kronos repo.") from exc

    kwargs = {"local_files_only": True} if args.local_files_only else {}
    tokenizer = KronosTokenizer.from_pretrained(args.tokenizer, **kwargs)
    tokenizer = tokenizer.to(device)
    tokenizer.eval()
    for param in tokenizer.parameters():
        param.requires_grad_(False)
    return tokenizer


def make_loader(dataset: LearnedTokenLMDataset, args: argparse.Namespace, device: torch.device) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )


@torch.no_grad()
def tokenize_batch(tokenizer: torch.nn.Module, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    encoded = tokenizer.encode(x, half=True)
    if not isinstance(encoded, (list, tuple)) or len(encoded) != 2:
        raise ValueError("Expected official Kronos tokenizer.encode(..., half=True) to return [s1, s2].")
    return encoded[0].long(), encoded[1].long()


def token_entropy(values: np.ndarray, vocab_size: int) -> tuple[int, float, float]:
    flat = values.reshape(-1)
    counts = np.bincount(flat.astype(np.int64), minlength=vocab_size)
    total = counts.sum()
    if total <= 0:
        return 0, float("nan"), float("nan")
    probs = counts[counts > 0] / total
    entropy = float(-(probs * np.log(probs)).sum())
    perplexity = float(np.exp(entropy))
    used = int((counts > 0).sum())
    return used, entropy, perplexity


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
    s1_vocab = int(2 ** int(getattr(tokenizer, "s1_bits", 10)))
    s2_vocab = int(2 ** int(getattr(tokenizer, "s2_bits", 10)))
    s1_used, s1_entropy, s1_ppl = token_entropy(s1_array, s1_vocab)
    s2_used, s2_entropy, s2_ppl = token_entropy(s2_array, s2_vocab)
    size_mb = cache_path.stat().st_size / (1024 * 1024)
    return {
        "split": split,
        "path": str(cache_path),
        "sample_count": int(len(dataset)),
        "window_length": int(s1_array.shape[1]),
        "s1_used_codes": s1_used,
        "s1_vocab_size": s1_vocab,
        "s1_entropy": s1_entropy,
        "s1_perplexity": s1_ppl,
        "s2_used_codes": s2_used,
        "s2_vocab_size": s2_vocab,
        "s2_entropy": s2_entropy,
        "s2_perplexity": s2_ppl,
        "return_nan_rate": float(np.isnan(returns_array).mean()),
        "size_mb": float(size_mb),
    }


def write_report(path: Path, args: argparse.Namespace, rows: list[dict[str, object]], tokenizer: torch.nn.Module) -> None:
    lines = [
        "# P53.5 Official Kronos Token Cache",
        "",
        "This cache uses the official Kronos tokenizer, then writes the same s1/s2/stamp/return format used by the P53 cached horizon adapter. It keeps the downstream adapter protocol fixed so the comparison isolates tokenizer quality.",
        "",
        f"- tokenizer: `{args.tokenizer}`",
        f"- local_files_only: {bool(args.local_files_only)}",
        f"- context_length: {args.context_length}",
        f"- prediction_length: {args.prediction_length}",
        f"- sample_size: {args.sample_size}",
        f"- tokenizer d_in: {getattr(tokenizer, 'd_in', 'unknown')}",
        f"- tokenizer s1/s2 bits: {getattr(tokenizer, 's1_bits', 'unknown')} / {getattr(tokenizer, 's2_bits', 'unknown')}",
        "",
        "| split | samples | window | s1 used | s1 ppl | s2 used | s2 ppl | return NaN rate | size MB |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            "| {split} | {sample_count} | {window_length} | {s1_used_codes}/{s1_vocab_size} | {s1_perplexity:.2f} | {s2_used_codes}/{s2_vocab_size} | {s2_perplexity:.2f} | {return_nan_rate:.6f} | {size_mb:.2f} |".format(
                **row
            )
        )
    lines.extend(
        [
            "",
            "Next step:",
            "- Train `train_p53_cached_horizon_adapter.py` with `--cache-prefix` set to this official-token cache.",
            "- Compare its h5/h20/h30 RankIC against deterministic P52 tokens and our return-aware learned tokenizer.",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    device = resolve_device(args.device)
    data = load_ohlcv(Path(args.ohlcv_data), args)
    tokenizer = load_official_tokenizer(args, device)
    cache_dir = Path(args.cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    metrics_dir = PROJECT_ROOT / "results" / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, object]] = []
    for split in ["train", "val", "test"]:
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
    write_report(report_path, args, rows, tokenizer)
    meta_path.write_text(
        json.dumps(
            {
                "args": vars(args),
                "tokenizer": {
                    "name": args.tokenizer,
                    "d_in": int(getattr(tokenizer, "d_in", -1)),
                    "d_model": int(getattr(tokenizer, "d_model", -1)),
                    "s1_bits": int(getattr(tokenizer, "s1_bits", -1)),
                    "s2_bits": int(getattr(tokenizer, "s2_bits", -1)),
                    "codebook_dim": int(getattr(tokenizer, "codebook_dim", -1)),
                },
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
