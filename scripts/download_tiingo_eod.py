from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download Tiingo daily EOD OHLCV data.")
    parser.add_argument("--symbols", nargs="+", required=True, help="Tiingo tickers, e.g. AAPL MSFT NVDA.")
    parser.add_argument("--start", default="2018-01-01")
    parser.add_argument("--end", default=None)
    parser.add_argument(
        "--output",
        default=str(PROJECT_ROOT / "data" / "processed" / "tiingo_us_daily_ohlcv.csv"),
    )
    parser.add_argument("--token-env", default="TIINGO_API_TOKEN")
    return parser.parse_args()


def fetch_prices(symbol: str, token: str, start: str, end: str | None) -> pd.DataFrame:
    params = {"startDate": start, "format": "json"}
    if end:
        params["endDate"] = end
    url = f"https://api.tiingo.com/tiingo/daily/{symbol}/prices?{urlencode(params)}"
    request = Request(url, headers={"Authorization": f"Token {token}"})
    try:
        with urlopen(request, timeout=60) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"Tiingo HTTP {exc.code} for {symbol}: {body[:500]}") from exc
    except URLError as exc:
        raise RuntimeError(f"Tiingo request failed for {symbol}: {exc}") from exc
    if not payload:
        return pd.DataFrame()
    frame = pd.DataFrame(payload)
    frame["symbol"] = symbol
    frame["date"] = pd.to_datetime(frame["date"]).dt.tz_localize(None).dt.date.astype(str)
    return frame


def normalize(frame: pd.DataFrame) -> pd.DataFrame:
    if frame.empty:
        return frame
    rename = {
        "adjOpen": "adj_open",
        "adjHigh": "adj_high",
        "adjLow": "adj_low",
        "adjClose": "adj_close",
        "adjVolume": "adj_volume",
        "divCash": "div_cash",
        "splitFactor": "split_factor",
    }
    frame = frame.rename(columns=rename)
    front = [
        "symbol",
        "date",
        "open",
        "high",
        "low",
        "close",
        "volume",
        "adj_open",
        "adj_high",
        "adj_low",
        "adj_close",
        "adj_volume",
        "div_cash",
        "split_factor",
    ]
    columns = [col for col in front if col in frame.columns]
    frame = frame[columns + [col for col in frame.columns if col not in columns]]
    frame["source"] = "tiingo"
    return frame.sort_values(["symbol", "date"]).reset_index(drop=True)


def main() -> None:
    args = parse_args()
    token = os.environ.get(args.token_env)
    if not token:
        raise SystemExit(f"Set {args.token_env} before running this script. Do not paste API tokens into chat.")
    frames = [fetch_prices(symbol, token, args.start, args.end) for symbol in args.symbols]
    data = normalize(pd.concat([frame for frame in frames if not frame.empty], ignore_index=True))
    if data.empty:
        raise SystemExit("No Tiingo rows downloaded.")
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    data.to_csv(output, index=False)
    print(f"Saved {len(data)} rows for {data['symbol'].nunique()} symbols: {output}")


if __name__ == "__main__":
    main()
