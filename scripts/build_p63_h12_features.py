from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(PROJECT_ROOT / ".cache" / "matplotlib"))

SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from tsfm_finance.data.features import build_financial_features  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build P63 h12 features on the exact P51/P60 all-A 300 symbol universe."
    )
    parser.add_argument(
        "--ohlcv-data",
        default=str(PROJECT_ROOT / "data" / "processed" / "baostock_all_a_daily_ohlcv.csv"),
    )
    parser.add_argument(
        "--source-features",
        default=str(PROJECT_ROOT / "data" / "processed" / "p51_all_a_300_features_h5_h20_h30.csv"),
        help="Feature CSV whose distinct symbols define the fixed all-A 300 benchmark universe.",
    )
    parser.add_argument(
        "--output",
        default=str(PROJECT_ROOT / "data" / "processed" / "p63_all_a_300_features_h12.csv"),
    )
    parser.add_argument(
        "--summary-output",
        default=str(PROJECT_ROOT / "data" / "processed" / "p63_all_a_300_features_h12_summary.csv"),
    )
    parser.add_argument("--horizon", type=int, default=12)
    parser.add_argument("--start-date", default="2016-01-01")
    parser.add_argument("--train-end", default="2021-12-31")
    parser.add_argument("--val-end", default="2023-12-31")
    parser.add_argument("--chunksize", type=int, default=500_000)
    return parser.parse_args()


def fixed_symbols(source_features: Path) -> list[str]:
    if not source_features.exists():
        raise FileNotFoundError(source_features)
    symbols = pd.read_csv(source_features, usecols=["symbol"])["symbol"].astype(str)
    out = sorted(symbols.dropna().drop_duplicates().tolist())
    if not out:
        raise ValueError(f"no symbols found in {source_features}")
    return out


def load_selected_ohlcv(path: Path, selected_symbols: set[str], start_date: str, chunksize: int) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(path)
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
        raise ValueError("selected all-A 300 universe has no OHLCV rows")
    return pd.concat(chunks, ignore_index=True)


def write_summary(features: pd.DataFrame, args: argparse.Namespace, path: Path) -> None:
    rows = [
        {
            "horizon": int(args.horizon),
            "symbol_count": int(features["symbol"].nunique()),
            "row_count": int(len(features)),
            "start_date": str(pd.to_datetime(features["date"]).min().date()),
            "end_date": str(pd.to_datetime(features["date"]).max().date()),
            "train_rows": int((features["split"] == "train").sum()),
            "val_rows": int((features["split"] == "val").sum()),
            "test_rows": int((features["split"] == "test").sum()),
            "source_features": str(args.source_features),
            "ohlcv_data": str(args.ohlcv_data),
        }
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False)


def main() -> None:
    args = parse_args()
    symbols = fixed_symbols(Path(args.source_features))
    ohlcv = load_selected_ohlcv(Path(args.ohlcv_data), set(symbols), args.start_date, args.chunksize)
    features = build_financial_features(
        ohlcv,
        horizons=[int(args.horizon)],
        train_end=args.train_end,
        val_end=args.val_end,
    )
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    features.to_csv(output, index=False)
    write_summary(features, args, Path(args.summary_output))
    print(
        "built P63 h12 features: "
        f"symbols={features['symbol'].nunique()} rows={len(features)} output={output}"
    )


if __name__ == "__main__":
    main()
