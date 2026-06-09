from __future__ import annotations

import argparse
import io
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download free daily OHLCV CSVs from Stooq.")
    parser.add_argument("--symbols", nargs="+", required=True, help="Tickers such as SPY QQQ NVDA AAPL.")
    parser.add_argument("--start", default="2018-01-01")
    parser.add_argument("--end", default=None)
    parser.add_argument(
        "--output",
        default=str(PROJECT_ROOT / "data" / "processed" / "stooq_us_daily_ohlcv.csv"),
    )
    return parser.parse_args()


def stooq_symbol(symbol: str) -> str:
    value = symbol.strip().lower()
    if "." not in value:
        value = f"{value}.us"
    return value


def compact_date(value: str | None) -> str | None:
    if not value:
        return None
    return value.replace("-", "")


def fetch_symbol(symbol: str, start: str, end: str | None) -> pd.DataFrame:
    query = {
        "s": stooq_symbol(symbol),
        "i": "d",
        "d1": compact_date(start),
    }
    if end:
        query["d2"] = compact_date(end)
    url = f"https://stooq.com/q/d/l/?{urlencode(query)}"
    request = Request(url, headers={"User-Agent": "Mozilla/5.0"})
    try:
        with urlopen(request, timeout=60) as response:
            raw = response.read().decode("utf-8", errors="replace")
    except HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"Stooq HTTP {exc.code} for {symbol}: {body[:300]}") from exc
    except URLError as exc:
        raise RuntimeError(f"Stooq request failed for {symbol}: {exc}") from exc
    if "No data" in raw or not raw.strip():
        return pd.DataFrame()
    try:
        frame = pd.read_csv(io.StringIO(raw))
    except pd.errors.ParserError:
        preview = raw[:200].replace("\n", " ")
        print(f"{symbol}: non-csv response skipped: {preview}")
        return pd.DataFrame()
    if frame.empty or "Date" not in frame.columns:
        preview = raw[:200].replace("\n", " ")
        print(f"{symbol}: missing Date column skipped: {preview}")
        return pd.DataFrame()
    frame = frame.rename(
        columns={
            "Date": "date",
            "Open": "open",
            "High": "high",
            "Low": "low",
            "Close": "close",
            "Volume": "volume",
        }
    )
    frame["symbol"] = symbol.upper()
    frame["source_symbol"] = stooq_symbol(symbol)
    frame["source"] = "stooq"
    return frame[["symbol", "date", "open", "high", "low", "close", "volume", "source", "source_symbol"]]


def main() -> None:
    args = parse_args()
    frames: list[pd.DataFrame] = []
    for symbol in args.symbols:
        frame = fetch_symbol(symbol, args.start, args.end)
        if frame.empty:
            print(f"{symbol}: no rows")
            continue
        frames.append(frame)
        print(f"{symbol}: {len(frame)} rows")
    if not frames:
        raise SystemExit("No Stooq rows downloaded.")
    data = pd.concat(frames, ignore_index=True).sort_values(["symbol", "date"])
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    data.to_csv(output, index=False)
    print(f"Saved {len(data)} rows for {data['symbol'].nunique()} symbols: {output}")


if __name__ == "__main__":
    main()
