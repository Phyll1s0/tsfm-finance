from __future__ import annotations

import argparse
import os
import socket
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import date
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

import pandas as pd


ADJUST_FLAGS = {
    "hfq": "1",
    "qfq": "2",
    "none": "3",
}

RAW_COLUMNS = [
    "date",
    "code",
    "open",
    "high",
    "low",
    "close",
    "preclose",
    "volume",
    "amount",
    "turn",
    "pctChg",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download all listed A-share daily OHLCV with baostock.")
    parser.add_argument("--start-date", default="2016-01-01")
    parser.add_argument("--end-date", default=str(date.today()))
    parser.add_argument("--adjust", choices=sorted(ADJUST_FLAGS), default="qfq")
    parser.add_argument("--max-symbols", type=int, default=0, help="0 means all active A-share stocks.")
    parser.add_argument("--sleep-seconds", type=float, default=0.02)
    parser.add_argument("--retries", type=int, default=2)
    parser.add_argument("--request-timeout", type=float, default=45.0)
    parser.add_argument("--relogin-every", type=int, default=500, help="Refresh baostock session every N symbols.")
    parser.add_argument("--workers", type=int, default=1, help="Parallel baostock sessions. Keep modest to avoid throttling.")
    parser.add_argument("--progress-every", type=int, default=50)
    parser.add_argument("--force", action="store_true", help="Re-download per-symbol raw files.")
    parser.add_argument(
        "--raw-dir",
        default=str(PROJECT_ROOT / "data" / "raw" / "baostock" / "all_a_daily"),
    )
    parser.add_argument(
        "--output",
        default=str(PROJECT_ROOT / "data" / "processed" / "baostock_all_a_daily_ohlcv.csv"),
    )
    parser.add_argument(
        "--manifest-output",
        default=str(PROJECT_ROOT / "configs" / "baostock_all_a_universe.csv"),
    )
    parser.add_argument(
        "--failures-output",
        default=str(PROJECT_ROOT / "results" / "logs" / "baostock_all_a_download_failures.csv"),
    )
    return parser.parse_args()


def to_symbol(baostock_code: str) -> str:
    market, code = baostock_code.split(".", 1)
    if market == "sh":
        return f"{code}.SS"
    if market == "sz":
        return f"{code}.SZ"
    if market == "bj":
        return f"{code}.BJ"
    raise ValueError(f"Unsupported baostock market code: {baostock_code}")


def market_name(baostock_code: str) -> str:
    market = baostock_code.split(".", 1)[0]
    return {"sh": "SSE", "sz": "SZSE", "bj": "BSE"}.get(market, market.upper())


def collect_result_rows(result) -> pd.DataFrame:
    rows: list[list[str]] = []
    while result.error_code == "0" and result.next():
        rows.append(result.get_row_data())
    if result.error_code != "0":
        raise RuntimeError(result.error_msg)
    return pd.DataFrame(rows, columns=result.fields)


def load_active_a_universe(bs, max_symbols: int) -> pd.DataFrame:
    result = bs.query_stock_basic()
    universe = collect_result_rows(result)
    if universe.empty:
        raise RuntimeError("baostock returned an empty stock universe.")

    universe = universe[(universe["type"] == "1") & (universe["status"] == "1")].copy()
    universe = universe[universe["code"].str.startswith(("sh.", "sz.", "bj."))].copy()
    universe["symbol"] = universe["code"].map(to_symbol)
    universe["market"] = universe["code"].map(market_name)
    universe = universe.rename(columns={"code_name": "name", "ipoDate": "ipo_date", "outDate": "out_date"})
    universe["region"] = "china_equity"
    universe["theme"] = "all_a_equity"
    universe["baskets"] = "all_a;china_a_all;baostock_all_a"
    universe = universe[
        ["symbol", "code", "name", "market", "region", "theme", "baskets", "ipo_date", "out_date", "type", "status"]
    ].sort_values("symbol")
    if max_symbols > 0:
        universe = universe.head(max_symbols)
    return universe.reset_index(drop=True)


def login_or_raise(bs) -> None:
    login = bs.login()
    if login.error_code != "0":
        raise RuntimeError(f"baostock login failed: {login.error_msg}")


def logout_quietly(bs) -> None:
    try:
        bs.logout()
    except Exception:
        pass


def normalize_history(frame: pd.DataFrame, symbol: str) -> pd.DataFrame:
    data = frame.copy()
    data.insert(0, "symbol", symbol)
    for column in ["open", "high", "low", "close", "preclose", "volume", "amount", "turn", "pctChg"]:
        data[column] = pd.to_numeric(data[column], errors="coerce")
    data["date"] = pd.to_datetime(data["date"], errors="coerce").dt.strftime("%Y-%m-%d")
    data = data.dropna(subset=["date", "open", "high", "low", "close"]).copy()
    data = data[data["volume"].fillna(0) > 0].copy()
    return data[
        [
            "symbol",
            "date",
            "open",
            "high",
            "low",
            "close",
            "volume",
            "amount",
            "turn",
            "pctChg",
            "preclose",
            "code",
        ]
    ].sort_values("date")


def download_one(bs, code: str, symbol: str, args: argparse.Namespace) -> pd.DataFrame:
    last_error = ""
    for attempt in range(args.retries + 1):
        result = bs.query_history_k_data_plus(
            code,
            ",".join(RAW_COLUMNS),
            start_date=args.start_date,
            end_date=args.end_date,
            frequency="d",
            adjustflag=ADJUST_FLAGS[args.adjust],
        )
        if result.error_code == "0":
            frame = collect_result_rows(result)
            return normalize_history(frame, symbol)
        last_error = result.error_msg
        time.sleep(0.5 * (attempt + 1))
    raise RuntimeError(last_error or f"failed to download {code}")


def combine_raw_files(raw_dir: Path, symbols: list[str], output: Path) -> tuple[int, int]:
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        output.unlink()

    total_rows = 0
    written_files = 0
    header = True
    for symbol in symbols:
        path = raw_dir / f"{symbol}.csv"
        if not path.exists():
            continue
        data = pd.read_csv(path)
        if data.empty:
            continue
        data.to_csv(output, mode="a", header=header, index=False)
        header = False
        total_rows += len(data)
        written_files += 1
    return written_files, total_rows


def download_records_worker(worker_id: int, records: list[dict], args_dict: dict) -> list[dict[str, str]]:
    import baostock as bs

    args = argparse.Namespace(**args_dict)
    socket.setdefaulttimeout(args.request_timeout)
    raw_dir = Path(args.raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)
    failures: list[dict[str, str]] = []
    login_or_raise(bs)
    try:
        for index, row in enumerate(records, start=1):
            if args.relogin_every > 0 and index > 1 and (index - 1) % args.relogin_every == 0:
                logout_quietly(bs)
                login_or_raise(bs)
                print(f"[worker {worker_id}] refreshed baostock session at {index}/{len(records)}", flush=True)
            symbol = row["symbol"]
            raw_path = raw_dir / f"{symbol}.csv"
            if raw_path.exists() and not args.force:
                if index % args.progress_every == 0:
                    print(f"[worker {worker_id}] [{index}/{len(records)}] skipped existing up to {symbol}", flush=True)
                continue
            try:
                data = download_one(bs, row["code"], symbol, args)
                data.to_csv(raw_path, index=False)
                if args.sleep_seconds > 0:
                    time.sleep(args.sleep_seconds)
            except Exception as exc:  # noqa: BLE001 - keep batch downloading after one bad symbol.
                failures.append({"symbol": symbol, "code": row["code"], "name": row["name"], "error": str(exc)})
            if index % args.progress_every == 0:
                print(f"[worker {worker_id}] [{index}/{len(records)}] downloaded/checked; failures={len(failures)}", flush=True)
    finally:
        logout_quietly(bs)
    return failures


def run_parallel_download(universe: pd.DataFrame, args: argparse.Namespace) -> list[dict[str, str]]:
    records = universe.to_dict("records")
    shards = [records[index :: args.workers] for index in range(args.workers)]
    args_dict = vars(args).copy()
    failures: list[dict[str, str]] = []
    print(f"Starting parallel download with workers={args.workers}", flush=True)
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        futures = {
            executor.submit(download_records_worker, worker_id, shard, args_dict): worker_id
            for worker_id, shard in enumerate(shards)
            if shard
        }
        for future in as_completed(futures):
            worker_id = futures[future]
            worker_failures = future.result()
            failures.extend(worker_failures)
            print(f"[worker {worker_id}] finished; failures={len(worker_failures)}", flush=True)
    return failures


def main() -> None:
    args = parse_args()
    raw_dir = Path(args.raw_dir)
    output = Path(args.output)
    manifest_output = Path(args.manifest_output)
    failures_output = Path(args.failures_output)
    raw_dir.mkdir(parents=True, exist_ok=True)
    manifest_output.parent.mkdir(parents=True, exist_ok=True)
    failures_output.parent.mkdir(parents=True, exist_ok=True)

    try:
        import baostock as bs
    except ImportError as exc:
        raise SystemExit("Please run with: uv run --with baostock --with pandas python ...") from exc

    try:
        login_or_raise(bs)
    except RuntimeError as exc:
        raise SystemExit(str(exc)) from exc

    failures: list[dict[str, str]] = []
    main_session_open = True
    try:
        universe = load_active_a_universe(bs, args.max_symbols)
        universe.to_csv(manifest_output, index=False)
        print(f"Universe symbols: {len(universe)}")
        print(f"Saved manifest: {manifest_output}")

        if args.workers <= 1:
            failures = download_records_worker(0, universe.to_dict("records"), vars(args).copy())
        else:
            logout_quietly(bs)
            main_session_open = False
            failures = run_parallel_download(universe, args)
    finally:
        if main_session_open:
            logout_quietly(bs)

    if failures:
        pd.DataFrame(failures).to_csv(failures_output, index=False)
    else:
        pd.DataFrame(columns=["symbol", "code", "name", "error"]).to_csv(failures_output, index=False)

    written_files, total_rows = combine_raw_files(raw_dir, universe["symbol"].tolist(), output)
    print(f"Saved combined OHLCV: {output}")
    print(f"Combined symbol files: {written_files}")
    print(f"Combined rows: {total_rows}")
    print(f"Saved failures: {failures_output} ({len(failures)} rows)")


if __name__ == "__main__":
    main()
