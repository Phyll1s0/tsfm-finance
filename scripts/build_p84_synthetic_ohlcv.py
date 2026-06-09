from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build a tiny synthetic A-share OHLCV set for P84 Transformer-MoE pipeline smoke tests."
    )
    parser.add_argument("--industry-labels", default=str(PROJECT_ROOT / "configs" / "a_share_industry_labels.csv"))
    parser.add_argument("--output", default=str(PROJECT_ROOT / "data" / "processed" / "p84_synthetic_ohlcv.csv"))
    parser.add_argument("--start-date", default="2020-01-01")
    parser.add_argument("--business-days", type=int, default=780)
    parser.add_argument("--industries", type=int, default=6)
    parser.add_argument("--symbols-per-industry", type=int, default=4)
    parser.add_argument("--seed", type=int, default=84)
    return parser.parse_args()


def read_industry_labels(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def choose_symbols(rows: list[dict[str, str]], industry_count: int, symbols_per_industry: int) -> list[dict[str, str]]:
    by_industry: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        industry = row.get("industry_l1", "unknown_industry") or "unknown_industry"
        if industry == "unknown_industry":
            continue
        by_industry[industry].append(row)
    ranked = sorted(by_industry.items(), key=lambda item: len(item[1]), reverse=True)
    selected: list[dict[str, str]] = []
    for industry, current_rows in ranked[:industry_count]:
        for row in current_rows[:symbols_per_industry]:
            item = dict(row)
            item["industry_l1"] = industry
            selected.append(item)
    if len(selected) < 6:
        raise RuntimeError("not enough symbols to build a synthetic P84 smoke universe")
    return selected


def synthetic_prices(selected: list[dict[str, str]], dates: pd.DatetimeIndex, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    industry_names = sorted({row["industry_l1"] for row in selected})
    industry_index = {industry: idx for idx, industry in enumerate(industry_names)}

    market = np.zeros(len(dates), dtype=float)
    industry_factors = np.zeros((len(industry_names), len(dates)), dtype=float)
    for day in range(1, len(dates)):
        market[day] = 0.92 * market[day - 1] + rng.normal(0.0, 0.003)
        for idx in range(len(industry_names)):
            industry_factors[idx, day] = 0.86 * industry_factors[idx, day - 1] + rng.normal(0.0, 0.004)

    rows: list[dict[str, object]] = []
    for symbol_idx, meta in enumerate(selected):
        industry_id = industry_index[meta["industry_l1"]]
        base_price = 15.0 + 2.0 * (symbol_idx % 7)
        log_price = np.log(base_price)
        symbol_state = rng.normal(0.0, 0.001)
        volume_level = rng.normal(13.2, 0.35)
        for day_idx, date in enumerate(dates):
            symbol_state = 0.80 * symbol_state + rng.normal(0.0, 0.0035)
            latent_return = 0.55 * market[day_idx] + 0.70 * industry_factors[industry_id, day_idx] + symbol_state
            latent_return += rng.normal(0.0, 0.006)
            prev_close = float(np.exp(log_price))
            log_price += float(np.clip(latent_return, -0.08, 0.08))
            close = float(np.exp(log_price))
            open_price = prev_close * float(np.exp(rng.normal(0.0, 0.004)))
            high = max(open_price, close) * (1.0 + abs(float(rng.normal(0.005, 0.004))))
            low = min(open_price, close) * max(0.50, 1.0 - abs(float(rng.normal(0.005, 0.004))))
            volume = float(np.exp(volume_level + rng.normal(0.0, 0.20)) * (1.0 + abs(latent_return) * 15.0))
            rows.append(
                {
                    "symbol": meta["symbol"],
                    "date": date.date().isoformat(),
                    "open": open_price,
                    "high": high,
                    "low": low,
                    "close": close,
                    "volume": volume,
                }
            )
    return pd.DataFrame(rows)


def main() -> None:
    args = parse_args()
    label_path = Path(args.industry_labels)
    if not label_path.exists():
        raise FileNotFoundError(label_path)
    selected = choose_symbols(read_industry_labels(label_path), args.industries, args.symbols_per_industry)
    dates = pd.bdate_range(args.start_date, periods=args.business_days)
    frame = synthetic_prices(selected, dates, args.seed)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output, index=False)
    coverage = frame["symbol"].nunique()
    print(f"wrote {output} rows={len(frame)} symbols={coverage} dates={len(dates)}")


if __name__ == "__main__":
    main()
