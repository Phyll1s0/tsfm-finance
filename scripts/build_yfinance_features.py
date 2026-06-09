from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(PROJECT_ROOT / ".cache" / "matplotlib"))

import pandas as pd

SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from tsfm_finance.data.features import build_financial_features, finlite_feature_columns
from tsfm_finance.data.universe import merge_symbol_lists, select_symbols_from_manifest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build market-aware OHLCV features for FinLite training.")
    parser.add_argument(
        "--data",
        default=str(PROJECT_ROOT / "data" / "processed" / "yfinance_daily_ohlcv.csv"),
        help="Input OHLCV CSV.",
    )
    parser.add_argument("--symbols", nargs="+", default=None, help="Optional symbols to keep.")
    parser.add_argument("--symbols-file", default=None, help="CSV manifest with symbol/name/region/theme/baskets.")
    parser.add_argument("--universe", nargs="+", default=None, help="Basket names from the symbols manifest.")
    parser.add_argument("--region", nargs="+", default=None, help="Optional regions from the symbols manifest.")
    parser.add_argument("--theme", nargs="+", default=None, help="Optional themes from the symbols manifest.")
    parser.add_argument(
        "--market-symbols",
        nargs="+",
        default=None,
        help="Symbols used to compute equal-weight market_return. Defaults to the selected universe.",
    )
    parser.add_argument("--horizons", type=int, nargs="+", default=[1, 5, 20])
    parser.add_argument("--train-end", default="2021-12-31")
    parser.add_argument("--val-end", default="2023-12-31")
    parser.add_argument(
        "--output",
        default=str(PROJECT_ROOT / "data" / "processed" / "yfinance_finlite_features.csv"),
    )
    parser.add_argument(
        "--summary-output",
        default=str(PROJECT_ROOT / "data" / "processed" / "yfinance_finlite_feature_summary.csv"),
    )
    parser.add_argument(
        "--drop-na",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Drop rows missing FinLite features or any requested target columns.",
    )
    return parser.parse_args()


def resolve_symbols(args: argparse.Namespace) -> list[str] | None:
    manifest_symbols: list[str] | None = None
    if args.symbols_file or args.universe or args.region or args.theme:
        manifest_symbols = select_symbols_from_manifest(
            path=args.symbols_file,
            baskets=args.universe,
            regions=args.region,
            themes=args.theme,
        )
    return merge_symbol_lists(manifest_symbols, args.symbols) or None


def summarize_features(features: pd.DataFrame) -> pd.DataFrame:
    return (
        features.groupby(["split", "symbol"], as_index=False)
        .agg(
            row_count=("date", "count"),
            start_date=("date", "min"),
            end_date=("date", "max"),
            mean_target_return_5=("target_return_5", "mean")
            if "target_return_5" in features.columns
            else ("date", "count"),
        )
        .sort_values(["split", "symbol"])
    )


def main() -> None:
    args = parse_args()
    data = pd.read_csv(args.data)
    symbols = resolve_symbols(args)
    if symbols is not None:
        data = data[data["symbol"].isin(symbols)].copy()
    if data.empty:
        raise SystemExit("No rows left after applying --symbols.")

    market_symbols = args.market_symbols
    if market_symbols is None and symbols is not None:
        market_symbols = symbols

    features = build_financial_features(
        data,
        horizons=args.horizons,
        market_symbols=market_symbols,
        train_end=args.train_end,
        val_end=args.val_end,
    )

    if args.drop_na:
        required_columns = finlite_feature_columns()
        for horizon in args.horizons:
            required_columns.extend(
                [
                    f"target_return_{horizon}",
                    f"target_direction_{horizon}",
                    f"target_realized_vol_{horizon}",
                ]
            )
        features = features.dropna(subset=required_columns).reset_index(drop=True)

    output_path = Path(args.output)
    summary_path = Path(args.summary_output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.parent.mkdir(parents=True, exist_ok=True)

    features.to_csv(output_path, index=False)
    summary = summarize_features(features)
    summary.to_csv(summary_path, index=False)

    print(f"Saved features: {output_path}")
    print(f"Saved summary: {summary_path}")
    print(f"Rows: {len(features)}")
    print(summary.groupby("split", as_index=False)["row_count"].sum().to_string(index=False))


if __name__ == "__main__":
    main()
