from __future__ import annotations

import argparse
import csv
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build P84 condition labels by combining all-A industry labels with watchlist/ETF theme labels."
    )
    parser.add_argument(
        "--base-industry-labels",
        default=str(PROJECT_ROOT / "configs" / "a_share_industry_labels.csv"),
    )
    parser.add_argument(
        "--stock-universes",
        default=str(PROJECT_ROOT / "configs" / "stock_universes.csv"),
    )
    parser.add_argument(
        "--output",
        default=str(PROJECT_ROOT / "configs" / "p84_condition_labels.csv"),
    )
    return parser.parse_args()


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def normalize_symbol(symbol: str) -> str:
    symbol = str(symbol).strip()
    lower = symbol.lower()
    if lower.startswith("sh."):
        return f"{symbol.split('.', 1)[1]}.SS"
    if lower.startswith("sz."):
        return f"{symbol.split('.', 1)[1]}.SZ"
    if lower.startswith("bj."):
        return f"{symbol.split('.', 1)[1]}.BJ"
    return symbol.upper()


def clean_label(value: str, fallback: str) -> str:
    value = str(value or "").strip()
    if not value:
        value = fallback
    return value.replace(" ", "_").replace("/", "_").replace(";", "_")


def build_rows(base_rows: list[dict[str, str]], stock_rows: list[dict[str, str]]) -> list[dict[str, str]]:
    out_by_symbol: dict[str, dict[str, str]] = {}
    for row in base_rows:
        symbol = normalize_symbol(row.get("symbol", ""))
        if not symbol:
            continue
        out_by_symbol[symbol] = {
            "symbol": symbol,
            "name": row.get("name", ""),
            "industry_l1": row.get("industry_l1", "unknown_industry") or "unknown_industry",
            "industry_l2": row.get("industry_l2", "unknown_industry") or "unknown_industry",
            "industry_l3": row.get("industry_l3", row.get("industry_l2", "unknown_industry")) or "unknown_industry",
            "industry_source": row.get("industry_source", "base_industry_labels") or "base_industry_labels",
            "baostock_code": row.get("baostock_code", ""),
        }

    for row in stock_rows:
        symbol = normalize_symbol(row.get("symbol", ""))
        if not symbol or symbol in out_by_symbol:
            continue
        region = clean_label(row.get("region", ""), "theme_region_unknown")
        theme = clean_label(row.get("theme", ""), "theme_unknown")
        baskets = clean_label(row.get("baskets", ""), theme)
        out_by_symbol[symbol] = {
            "symbol": symbol,
            "name": row.get("name", ""),
            "industry_l1": region,
            "industry_l2": f"{region}_{theme}",
            "industry_l3": f"{region}_{baskets}",
            "industry_source": "stock_universes_theme",
            "baostock_code": "",
        }

    return [out_by_symbol[symbol] for symbol in sorted(out_by_symbol)]


def main() -> None:
    args = parse_args()
    rows = build_rows(read_csv(Path(args.base_industry_labels)), read_csv(Path(args.stock_universes)))
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["symbol", "name", "industry_l1", "industry_l2", "industry_l3", "industry_source", "baostock_code"]
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    source_counts: dict[str, int] = {}
    for row in rows:
        source_counts[row["industry_source"]] = source_counts.get(row["industry_source"], 0) + 1
    print(f"wrote {output} rows={len(rows)} sources={source_counts}")


if __name__ == "__main__":
    main()
