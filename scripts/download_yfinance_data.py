from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from tsfm_finance.data.universe import merge_symbol_lists, select_symbols_from_manifest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download daily OHLCV data from Yahoo Finance.")
    parser.add_argument(
        "--symbols",
        nargs="+",
        default=None,
    )
    parser.add_argument("--symbols-file", default=None, help="CSV manifest with symbol/name/region/theme/baskets.")
    parser.add_argument("--universe", nargs="+", default=None, help="Basket names from the symbols manifest.")
    parser.add_argument("--region", nargs="+", default=None, help="Optional regions from the symbols manifest.")
    parser.add_argument("--theme", nargs="+", default=None, help="Optional themes from the symbols manifest.")
    parser.add_argument("--start", default="2018-01-01")
    parser.add_argument("--end", default=None)
    parser.add_argument("--auto-adjust", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument(
        "--output",
        default=str(PROJECT_ROOT / "data" / "processed" / "yfinance_daily_ohlcv.csv"),
        help="Processed combined OHLCV CSV path.",
    )
    return parser.parse_args()


def resolve_symbols(args: argparse.Namespace) -> list[str]:
    manifest_symbols: list[str] | None = None
    if args.symbols_file or args.universe or args.region or args.theme:
        manifest_symbols = select_symbols_from_manifest(
            path=args.symbols_file,
            baskets=args.universe,
            regions=args.region,
            themes=args.theme,
        )
    fallback_symbols = None
    if manifest_symbols is None and args.symbols is None:
        fallback_symbols = ["AAPL", "MSFT", "NVDA", "TSLA", "BTC-USD", "ETH-USD"]
    symbols = merge_symbol_lists(manifest_symbols, args.symbols, fallback_symbols)
    if not symbols:
        raise SystemExit("No symbols selected.")
    return symbols


def normalize_yfinance_frame(symbol: str, frame: pd.DataFrame) -> pd.DataFrame:
    if frame.empty:
        raise ValueError(f"No data returned for {symbol}")

    data = frame.copy()
    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)

    data = data.reset_index()
    data.columns = [str(col).strip().lower().replace(" ", "_") for col in data.columns]
    if "date" not in data.columns and "datetime" in data.columns:
        data = data.rename(columns={"datetime": "date"})

    required = ["date", "open", "high", "low", "close", "volume"]
    missing = [col for col in required if col not in data.columns]
    if missing:
        raise ValueError(f"{symbol} data missing columns: {missing}")

    data = data[required].copy()
    data = data.dropna(subset=["open", "high", "low", "close"])
    data["symbol"] = symbol
    data["date"] = pd.to_datetime(data["date"]).dt.date
    return data[["symbol", "date", "open", "high", "low", "close", "volume"]]


def main() -> None:
    try:
        import yfinance as yf
    except ImportError as exc:
        raise SystemExit("yfinance is not installed. Run: pip install yfinance") from exc

    args = parse_args()
    symbols = resolve_symbols(args)
    raw_dir = PROJECT_ROOT / "data" / "raw" / "yfinance"
    processed_dir = PROJECT_ROOT / "data" / "processed"
    raw_dir.mkdir(parents=True, exist_ok=True)
    processed_dir.mkdir(parents=True, exist_ok=True)

    processed_frames: list[pd.DataFrame] = []
    print(f"Downloading {len(symbols)} symbols: {' '.join(symbols)}")
    for symbol in symbols:
        raw = yf.download(
            symbol,
            start=args.start,
            end=args.end,
            auto_adjust=args.auto_adjust,
            progress=False,
            threads=False,
        )
        raw_path = raw_dir / f"{symbol.replace('/', '-')}.csv"
        raw.to_csv(raw_path)

        normalized = normalize_yfinance_frame(symbol, raw)
        processed_frames.append(normalized)
        print(f"{symbol}: {len(normalized)} rows -> {raw_path}")

    combined = pd.concat(processed_frames, ignore_index=True)
    combined_path = Path(args.output)
    combined_path.parent.mkdir(parents=True, exist_ok=True)
    combined.to_csv(combined_path, index=False)
    print(f"Saved combined processed data: {combined_path}")


if __name__ == "__main__":
    main()
