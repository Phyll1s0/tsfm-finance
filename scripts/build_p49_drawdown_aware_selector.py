from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]


SUMMARY_COLUMNS = [
    "raw_rankic_mean",
    "board_neutral_rankic_mean",
    "mean_net_long_only_return",
    "mean_turnover",
    "max_drawdown",
    "top_mean_risk_score",
    "top_low_liquidity_rate",
    "top_low_price_rate",
    "top_st_like_rate",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="P49 drawdown-aware selector for rolling all-A financial benchmarks."
    )
    parser.add_argument(
        "--summary",
        default=str(PROJECT_ROOT / "results" / "metrics" / "p46_rolling_summary.csv"),
    )
    parser.add_argument(
        "--by-window",
        default=str(PROJECT_ROOT / "results" / "metrics" / "p46_rolling_by_window.csv"),
    )
    parser.add_argument(
        "--selection-output",
        default=str(PROJECT_ROOT / "results" / "metrics" / "p49_drawdown_aware_selector.csv"),
    )
    parser.add_argument(
        "--report-output",
        default=str(PROJECT_ROOT / "results" / "metrics" / "p49_drawdown_aware_selector_report.md"),
    )
    parser.add_argument("--risk-margin-over-global", type=float, default=0.02)
    parser.add_argument("--max-low-price-rate", type=float, default=0.03)
    parser.add_argument("--max-st-like-rate", type=float, default=0.02)
    parser.add_argument("--max-drawdown-worse-than-global", type=float, default=0.03)
    return parser.parse_args()


def as_float(value: object) -> float:
    if value is None:
        return float("nan")
    text = str(value).strip()
    if not text:
        return float("nan")
    try:
        return float(text)
    except ValueError:
        return float("nan")


def read_csv(path: Path) -> list[dict[str, object]]:
    if not path.exists():
        return []
    rows: list[dict[str, object]] = []
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            clean: dict[str, object] = dict(row)
            if "horizon" in clean:
                clean["horizon"] = int(float(str(clean["horizon"])))
            for column in SUMMARY_COLUMNS + [
                "within_board_rankic_mean",
                "mean_top_minus_bottom_return",
                "selected_guard_shrinkage",
            ]:
                if column in clean:
                    clean[column] = as_float(clean[column])
            rows.append(clean)
    return rows


def minmax(values: list[float], higher_is_better: bool = True) -> list[float]:
    finite = [value for value in values if value == value]
    if len(finite) <= 1:
        out = [0.0 for _ in values]
    else:
        lo = min(finite)
        hi = max(finite)
        if abs(hi - lo) < 1e-12:
            out = [0.0 for _ in values]
        else:
            out = [0.0 if value != value else (value - lo) / (hi - lo) for value in values]
    if not higher_is_better:
        out = [1.0 - value for value in out]
    return out


def key(row: dict[str, object]) -> tuple[int, str]:
    return int(row["horizon"]), str(row["model"])


def window_stats(by_window: list[dict[str, object]]) -> dict[tuple[int, str], dict[str, float]]:
    grouped: dict[tuple[int, str], list[dict[str, object]]] = defaultdict(list)
    for row in by_window:
        grouped[key(row)].append(row)
    stats: dict[tuple[int, str], dict[str, float]] = {}
    for group_key, rows in grouped.items():
        board_values = [float(row["board_neutral_rankic_mean"]) for row in rows]
        net_values = [float(row["mean_net_long_only_return"]) for row in rows]
        drawdowns = [float(row["max_drawdown"]) for row in rows]
        stats[group_key] = {
            "window_count": float(len(rows)),
            "positive_board_neutral_window_rate": sum(value > 0 for value in board_values) / max(len(board_values), 1),
            "positive_net_window_rate": sum(value > 0 for value in net_values) / max(len(net_values), 1),
            "worst_window_board_neutral_rankic": min(board_values) if board_values else float("nan"),
            "worst_window_net_return": min(net_values) if net_values else float("nan"),
            "worst_window_drawdown": min(drawdowns) if drawdowns else float("nan"),
        }
    return stats


def horizon_weights(horizon: int) -> dict[str, float]:
    if horizon <= 20:
        return {
            "rank": 0.34,
            "net": 0.18,
            "turnover": 0.14,
            "drawdown": 0.17,
            "risk": 0.10,
            "stability": 0.07,
        }
    return {
        "rank": 0.30,
        "net": 0.22,
        "turnover": 0.10,
        "drawdown": 0.20,
        "risk": 0.10,
        "stability": 0.08,
    }


def add_scores(rows: list[dict[str, object]]) -> None:
    grouped: dict[int, list[dict[str, object]]] = defaultdict(list)
    for row in rows:
        grouped[int(row["horizon"])].append(row)
    for horizon, horizon_rows in grouped.items():
        rank = minmax([float(row["board_neutral_rankic_mean"]) for row in horizon_rows], True)
        net = minmax([float(row["mean_net_long_only_return"]) for row in horizon_rows], True)
        turnover = minmax([float(row["mean_turnover"]) for row in horizon_rows], False)
        drawdown = minmax([float(row["max_drawdown"]) for row in horizon_rows], True)
        risk = minmax([float(row["top_mean_risk_score"]) for row in horizon_rows], False)
        stability = minmax([float(row["positive_net_window_rate"]) for row in horizon_rows], True)
        weights = horizon_weights(horizon)
        for index, row in enumerate(horizon_rows):
            row["p49_rank_score"] = rank[index]
            row["p49_net_score"] = net[index]
            row["p49_turnover_score"] = turnover[index]
            row["p49_drawdown_score"] = drawdown[index]
            row["p49_risk_score"] = risk[index]
            row["p49_stability_score"] = stability[index]
            row["p49_drawdown_aware_score"] = (
                weights["rank"] * rank[index]
                + weights["net"] * net[index]
                + weights["turnover"] * turnover[index]
                + weights["drawdown"] * drawdown[index]
                + weights["risk"] * risk[index]
                + weights["stability"] * stability[index]
            )


def passes_guard(row: dict[str, object], global_row: dict[str, object], args: argparse.Namespace) -> bool:
    if float(row["board_neutral_rankic_mean"]) < float(global_row["board_neutral_rankic_mean"]):
        return False
    if float(row["top_mean_risk_score"]) > float(global_row["top_mean_risk_score"]) + args.risk_margin_over_global:
        return False
    if float(row["top_low_price_rate"]) > args.max_low_price_rate:
        return False
    if float(row["top_st_like_rate"]) > args.max_st_like_rate:
        return False
    if float(row["max_drawdown"]) < float(global_row["max_drawdown"]) - args.max_drawdown_worse_than_global:
        return False
    return True


def choose(rows: list[dict[str, object]], args: argparse.Namespace) -> list[dict[str, object]]:
    grouped: dict[int, list[dict[str, object]]] = defaultdict(list)
    for row in rows:
        grouped[int(row["horizon"])].append(row)
    selections: list[dict[str, object]] = []
    for horizon, horizon_rows in sorted(grouped.items()):
        global_row = next((row for row in horizon_rows if str(row["model"]) == "global_hgb"), horizon_rows[0])
        research = max(
            horizon_rows,
            key=lambda row: (float(row["board_neutral_rankic_mean"]), float(row["mean_net_long_only_return"])),
        )
        drawdown_aware = max(horizon_rows, key=lambda row: float(row["p49_drawdown_aware_score"]))
        guarded_candidates = [row for row in horizon_rows if passes_guard(row, global_row, args)]
        guarded = max(
            guarded_candidates or [global_row],
            key=lambda row: float(row["p49_drawdown_aware_score"]),
        )
        for decision_type, row, reason in [
            ("research_rankic_leader", research, "highest rolling board-neutral RankIC"),
            ("drawdown_aware_leader", drawdown_aware, "highest horizon-specific drawdown-aware composite score"),
            ("guarded_deployment", guarded, "passes global-relative risk/drawdown guard"),
        ]:
            out = {
                "horizon": horizon,
                "decision_type": decision_type,
                "selected_model": row["model"],
                "selection_reason": reason,
            }
            for column in SUMMARY_COLUMNS + [
                "window_count",
                "positive_net_window_rate",
                "worst_window_board_neutral_rankic",
                "worst_window_net_return",
                "p49_drawdown_aware_score",
            ]:
                out[column] = row.get(column, "")
            selections.append(out)
    return selections


def write_csv(rows: list[dict[str, object]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys()) if rows else []
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def fmt(value: object) -> str:
    if isinstance(value, float):
        return f"{value:.6f}"
    return str(value)


def markdown_table(rows: list[dict[str, object]], columns: list[str]) -> str:
    lines = ["| " + " | ".join(columns) + " |", "| " + " | ".join(["---"] * len(columns)) + " |"]
    for row in rows:
        lines.append("| " + " | ".join(fmt(row.get(column, "")) for column in columns) + " |")
    return "\n".join(lines)


def write_report(rows: list[dict[str, object]], path: Path) -> None:
    columns = [
        "horizon",
        "decision_type",
        "selected_model",
        "board_neutral_rankic_mean",
        "mean_net_long_only_return",
        "mean_turnover",
        "max_drawdown",
        "top_mean_risk_score",
        "positive_net_window_rate",
        "worst_window_net_return",
        "p49_drawdown_aware_score",
    ]
    lines = [
        "# P49 Drawdown-aware Selector",
        "",
        "目的：在 P47 的 RankIC/risk selector 之外，把 max drawdown、turnover 和 window stability 放进选择目标。",
        "",
        "## Selection",
        "",
        markdown_table(rows, columns),
        "",
        "## Notes",
        "",
        "- `research_rankic_leader` is still the pure alpha claim.",
        "- `drawdown_aware_leader` is the best paper benchmark after adding drawdown/turnover/stability.",
        "- `guarded_deployment` is the cautious demo/default choice under global-relative guards.",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    summary = read_csv(Path(args.summary))
    by_window = read_csv(Path(args.by_window))
    stats = window_stats(by_window)
    for row in summary:
        row.update(stats.get(key(row), {}))
    add_scores(summary)
    selections = choose(summary, args)
    write_csv(selections, Path(args.selection_output))
    write_report(selections, Path(args.report_output))
    print(f"Wrote {args.selection_output}")
    print(f"Wrote {args.report_output}")


if __name__ == "__main__":
    main()
