from __future__ import annotations

import argparse
import csv
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_WEIGHTS = {
    5: 0.061271,
    10: 0.073608,
    30: 0.075836,
    90: 0.080630,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Aggregate personal watchlist scores across horizons.")
    parser.add_argument("--as-of-date", default="2026-05-29")
    parser.add_argument("--horizons", type=int, nargs="+", default=[5, 10, 30, 90])
    parser.add_argument(
        "--score-template",
        default=str(PROJECT_ROOT / "results" / "scores" / "finlite_ridge_personal_watchlist_{date}_h{horizon}_scores.csv"),
    )
    parser.add_argument(
        "--manifest",
        default=str(PROJECT_ROOT / "configs" / "stock_universes.csv"),
    )
    parser.add_argument(
        "--output",
        default=str(PROJECT_ROOT / "results" / "scores" / "personal_watchlist_{date}_multihorizon_consensus.csv"),
    )
    parser.add_argument(
        "--h30-override-score-file",
        default=None,
        help="Optional TSMixer h30 score CSV. When set, replaces the Ridge h30 score file.",
    )
    parser.add_argument(
        "--h30-override-weight",
        type=float,
        default=0.121102,
        help="Weight to use when --h30-override-score-file is provided.",
    )
    return parser.parse_args()


def read_manifest(path: Path) -> dict[str, dict[str, str]]:
    if not path.exists():
        return {}
    with path.open(newline="", encoding="utf-8") as handle:
        return {row["symbol"]: row for row in csv.DictReader(handle)}


def is_etf(row: dict[str, str]) -> bool:
    text = " ".join([row.get("name", ""), row.get("theme", ""), row.get("baskets", "")]).lower()
    return "etf" in text


def is_ai_or_tech(row: dict[str, str]) -> bool:
    symbol = row.get("symbol", "")
    name = row.get("name", "")
    theme = row.get("theme", "").lower()
    baskets = row.get("baskets", "").lower()
    combined = " ".join([symbol, name, theme, baskets]).lower()
    english_keywords = [
        "cloud",
        "semiconductor",
        "chip",
        "display",
        "computer",
        "communication",
        "electronics",
        "robot",
        "intelligent",
        "telecom",
        "科创",
        "star50",
        "star_ai",
        "game",
    ]
    chinese_keywords = [
        "科创",
        "半导体",
        "芯片",
        "人工智能",
        "云计算",
        "通信",
        "电子",
        "面板",
        "游戏",
        "动漫",
        "机器人",
        "智能制造",
        "电信",
        "科大讯飞",
        "京东方",
        "tcl",
    ]
    has_ai_token = (
        theme == "ai"
        or theme.startswith("ai_")
        or theme.endswith("_ai")
        or "_ai_" in theme
        or "personal_ai" in baskets
    )
    return has_ai_token or any(keyword in combined for keyword in english_keywords + chinese_keywords)


def load_scores(path: Path, horizon: int) -> dict[str, dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        rows = {}
        for row in csv.DictReader(handle):
            symbol = row["symbol"]
            rows[symbol] = {
                f"rank_h{horizon}": row["rank"],
                f"percentile_h{horizon}": row["percentile"],
                f"score_h{horizon}": row["pred_relative_return_score"],
                "symbol": symbol,
                "name": row.get("name", ""),
                "theme": row.get("theme", ""),
                "as_of_date": row.get("as_of_date", ""),
                "close": row.get("close", ""),
            }
        return rows


def load_tsmixer_scores(path: Path, horizon: int) -> dict[str, dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        rows = {}
        for row in csv.DictReader(handle):
            symbol = row["symbol"]
            percentile = row.get("percentile") or row.get("ensemble_rank_score", "")
            score = row.get("mean_pred_relative_return_score") or row.get("pred_relative_return_score", "")
            rows[symbol] = {
                f"rank_h{horizon}": row["rank"],
                f"percentile_h{horizon}": percentile,
                f"score_h{horizon}": score,
                "symbol": symbol,
                "name": row.get("name", ""),
                "theme": row.get("theme", ""),
                "as_of_date": row.get("as_of_date", ""),
                "close": row.get("close", ""),
            }
        return rows


def to_float(value: str, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def aggregate(args: argparse.Namespace) -> list[dict[str, str]]:
    manifest = read_manifest(Path(args.manifest))
    by_symbol: dict[str, dict[str, str]] = {}
    weights = DEFAULT_WEIGHTS.copy()
    if args.h30_override_score_file:
        weights[30] = args.h30_override_weight
    for horizon in args.horizons:
        if horizon == 30 and args.h30_override_score_file:
            path = Path(args.h30_override_score_file)
            horizon_rows = load_tsmixer_scores(path, horizon)
        else:
            path = Path(args.score_template.format(date=args.as_of_date, horizon=horizon))
            horizon_rows = load_scores(path, horizon)
        for symbol, row in horizon_rows.items():
            existing = by_symbol.setdefault(symbol, {})
            existing.update(row)

    weight_sum = sum(weights.get(horizon, 1.0) for horizon in args.horizons)
    rows: list[dict[str, str]] = []
    for symbol, row in by_symbol.items():
        weighted_percentile = 0.0
        ranks: list[int] = []
        for horizon in args.horizons:
            weight = weights.get(horizon, 1.0)
            weighted_percentile += weight * to_float(row.get(f"percentile_h{horizon}", "0"))
            rank_value = int(to_float(row.get(f"rank_h{horizon}", "0")))
            if rank_value:
                ranks.append(rank_value)
        consensus = weighted_percentile / weight_sum if weight_sum else 0.0
        info = manifest.get(symbol, {})
        row["baskets"] = info.get("baskets", "")
        row["asset_type"] = "etf" if is_etf({**info, **row}) else "stock"
        row["is_ai_or_tech"] = "1" if is_ai_or_tech({**info, **row}) else "0"
        row["consensus_score"] = f"{consensus:.8f}"
        row["average_rank"] = f"{(sum(ranks) / len(ranks)):.4f}" if ranks else ""
        row["rank_range"] = str(max(ranks) - min(ranks)) if ranks else ""
        row["best_horizon_rank"] = str(min(ranks)) if ranks else ""
        row["worst_horizon_rank"] = str(max(ranks)) if ranks else ""
        rows.append(row)

    rows.sort(key=lambda item: (-to_float(item["consensus_score"]), to_float(item.get("average_rank", "999"))))
    for idx, row in enumerate(rows, start=1):
        row["consensus_rank"] = str(idx)
        rank = idx
        n = len(rows)
        top_cut = max(1, round(n * 0.2))
        bottom_cut = max(1, round(n * 0.2))
        if rank <= top_cut:
            row["consensus_bucket"] = "top_multihorizon"
        elif rank > n - bottom_cut:
            row["consensus_bucket"] = "bottom_multihorizon"
        else:
            row["consensus_bucket"] = "neutral"
    return rows


def main() -> None:
    args = parse_args()
    rows = aggregate(args)
    output = Path(args.output.format(date=args.as_of_date))
    output.parent.mkdir(parents=True, exist_ok=True)
    columns = [
        "consensus_rank",
        "symbol",
        "name",
        "asset_type",
        "is_ai_or_tech",
        "theme",
        "as_of_date",
        "close",
        "consensus_score",
        "average_rank",
        "rank_range",
        "best_horizon_rank",
        "worst_horizon_rank",
        "rank_h5",
        "rank_h10",
        "rank_h30",
        "rank_h90",
        "score_h5",
        "score_h10",
        "score_h30",
        "score_h90",
        "consensus_bucket",
        "baskets",
    ]
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)

    def show(title: str, subset: list[dict[str, str]], limit: int = 12) -> None:
        print(f"\n{title}")
        for row in subset[:limit]:
            print(
                f"{row['consensus_rank']:>2} {row['symbol']:<10} {row.get('name',''):<18} "
                f"score={to_float(row['consensus_score']):.4f} "
                f"r5/r10/r30/r90={row.get('rank_h5','')}/{row.get('rank_h10','')}/"
                f"{row.get('rank_h30','')}/{row.get('rank_h90','')} "
                f"type={row['asset_type']} theme={row.get('theme','')}"
            )

    show("Top overall", rows)
    show("Top stock-only", [row for row in rows if row["asset_type"] == "stock"])
    show("Top AI/tech-related", [row for row in rows if row["is_ai_or_tech"] == "1"])
    show("Bottom overall", list(reversed(rows)))
    print(f"\nSaved consensus: {output}")


if __name__ == "__main__":
    main()
