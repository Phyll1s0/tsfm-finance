#!/usr/bin/env python3
"""Build P51/P60 all-A feature CSVs without training a model."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(PROJECT_ROOT / ".cache" / "matplotlib"))

SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from tsfm_finance.data.features import build_financial_features  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build all-A h5/h20/h30 feature files for P51/P60/P84.")
    parser.add_argument(
        "--ohlcv-data",
        default=str(PROJECT_ROOT / "data" / "processed" / "baostock_all_a_daily_ohlcv.csv"),
    )
    parser.add_argument("--sample-sizes", nargs="+", default=["300", "1000"])
    parser.add_argument("--horizons", type=int, nargs="+", default=[5, 20, 30])
    parser.add_argument("--min-history-days", type=int, default=720)
    parser.add_argument("--start-date", default="2016-01-01")
    parser.add_argument("--train-end", default="2021-12-31")
    parser.add_argument("--val-end", default="2023-12-31")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--chunksize", type=int, default=500_000)
    parser.add_argument("--output-dir", default=str(PROJECT_ROOT / "data" / "processed"))
    parser.add_argument(
        "--summary-output",
        default=str(PROJECT_ROOT / "results" / "metrics" / "p51_all_a_feature_recovery_summary.csv"),
    )
    return parser.parse_args()


def parse_sample_size(value: str, eligible_count: int) -> int:
    value = str(value).strip().lower()
    if value in {"all", "full"}:
        return eligible_count
    size = int(value)
    if size <= 0:
        raise ValueError(f"sample size must be positive: {value}")
    return min(size, eligible_count)


def summarize_availability(path: Path, start_date: str, chunksize: int) -> pd.DataFrame:
    parts: list[pd.DataFrame] = []
    start_ts = pd.Timestamp(start_date)
    for chunk in pd.read_csv(path, usecols=["symbol", "date"], chunksize=chunksize):
        chunk["symbol"] = chunk["symbol"].astype(str)
        chunk["date"] = pd.to_datetime(chunk["date"], errors="coerce")
        chunk = chunk[chunk["date"] >= start_ts]
        if chunk.empty:
            continue
        parts.append(
            chunk.groupby("symbol", as_index=False).agg(
                row_count=("date", "count"),
                start_date=("date", "min"),
                end_date=("date", "max"),
            )
        )
    if not parts:
        return pd.DataFrame(columns=["symbol", "row_count", "start_date", "end_date"])
    summary = pd.concat(parts, ignore_index=True)
    return (
        summary.groupby("symbol", as_index=False)
        .agg(row_count=("row_count", "sum"), start_date=("start_date", "min"), end_date=("end_date", "max"))
        .sort_values("symbol")
        .reset_index(drop=True)
    )


def load_selected_ohlcv(path: Path, selected_symbols: set[str], start_date: str, chunksize: int) -> pd.DataFrame:
    chunks: list[pd.DataFrame] = []
    start_ts = pd.Timestamp(start_date)
    for chunk in pd.read_csv(path, chunksize=chunksize):
        chunk["symbol"] = chunk["symbol"].astype(str)
        chunk = chunk[chunk["symbol"].isin(selected_symbols)].copy()
        if chunk.empty:
            continue
        chunk["date"] = pd.to_datetime(chunk["date"], errors="coerce")
        chunk = chunk[chunk["date"] >= start_ts]
        if not chunk.empty:
            chunks.append(chunk)
    if not chunks:
        raise ValueError("selected symbol universe has no OHLCV rows")
    return pd.concat(chunks, ignore_index=True)


def output_name(sample_size: str, horizons: list[int]) -> str:
    h_part = "_".join(f"h{horizon}" for horizon in horizons)
    return f"p51_all_a_{sample_size}_features_{h_part}.csv"


def build_one(
    ohlcv_path: Path,
    eligible_symbols: np.ndarray,
    sample_size_label: str,
    args: argparse.Namespace,
) -> dict[str, object]:
    rng = np.random.default_rng(args.seed)
    symbols = eligible_symbols.copy()
    rng.shuffle(symbols)
    sample_size = parse_sample_size(sample_size_label, len(symbols))
    selected = set(symbols[:sample_size])
    ohlcv = load_selected_ohlcv(ohlcv_path, selected, args.start_date, args.chunksize)
    features = build_financial_features(
        ohlcv,
        horizons=args.horizons,
        train_end=args.train_end,
        val_end=args.val_end,
    )
    output = Path(args.output_dir) / output_name(str(sample_size_label), args.horizons)
    output.parent.mkdir(parents=True, exist_ok=True)
    features.to_csv(output, index=False)
    return {
        "sample_size_label": sample_size_label,
        "sample_size_actual": int(sample_size),
        "symbol_count": int(features["symbol"].nunique()),
        "row_count": int(len(features)),
        "train_rows": int((features["split"] == "train").sum()),
        "val_rows": int((features["split"] == "val").sum()),
        "test_rows": int((features["split"] == "test").sum()),
        "start_date": str(pd.to_datetime(features["date"]).min().date()),
        "end_date": str(pd.to_datetime(features["date"]).max().date()),
        "output": str(output),
    }


def main() -> None:
    args = parse_args()
    ohlcv_path = Path(args.ohlcv_data)
    if not ohlcv_path.exists():
        raise FileNotFoundError(ohlcv_path)
    availability = summarize_availability(ohlcv_path, args.start_date, args.chunksize)
    eligible = availability[availability["row_count"] >= args.min_history_days].copy()
    if eligible.empty:
        raise ValueError("no eligible symbols found for all-A feature building")
    eligible_symbols = eligible["symbol"].sort_values().to_numpy()
    rows = []
    for sample_size in args.sample_sizes:
        row = build_one(ohlcv_path, eligible_symbols, str(sample_size), args)
        rows.append(row)
        print(
            "built features "
            f"sample={row['sample_size_label']} symbols={row['symbol_count']} rows={row['row_count']} "
            f"output={row['output']}",
            flush=True,
        )
    summary = Path(args.summary_output)
    summary.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(summary, index=False)
    print(f"wrote summary {summary}", flush=True)


if __name__ == "__main__":
    main()
