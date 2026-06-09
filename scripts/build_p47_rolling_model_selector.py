from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]


METRIC_COLUMNS = [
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
        description="P47 rolling-aware selector that separates alpha research and risk-controlled deployment choices."
    )
    parser.add_argument(
        "--summary",
        default=str(PROJECT_ROOT / "results" / "metrics" / "p46_rolling_summary.csv"),
    )
    parser.add_argument(
        "--selection-output",
        default=str(PROJECT_ROOT / "results" / "metrics" / "p47_rolling_model_selector.csv"),
    )
    parser.add_argument(
        "--report-output",
        default=str(PROJECT_ROOT / "results" / "metrics" / "p47_rolling_model_selector_report.md"),
    )
    parser.add_argument("--risk-margin-over-global", type=float, default=0.02)
    parser.add_argument("--max-low-liquidity-rate", type=float, default=0.50)
    parser.add_argument("--max-low-price-rate", type=float, default=0.03)
    parser.add_argument("--max-st-like-rate", type=float, default=0.02)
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


def read_summary(path: Path) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            clean: dict[str, object] = dict(row)
            clean["horizon"] = int(float(str(row["horizon"])))
            clean["windows"] = int(float(str(row["windows"])))
            for column in METRIC_COLUMNS:
                clean[column] = as_float(row.get(column))
            rows.append(clean)
    return rows


def minmax(values: list[float], higher_is_better: bool = True) -> list[float]:
    finite = [value for value in values if value == value]
    if len(finite) <= 1:
        return [0.0 for _ in values]
    lo = min(finite)
    hi = max(finite)
    if abs(hi - lo) < 1e-12:
        out = [0.0 for _ in values]
    else:
        out = [0.0 if value != value else (value - lo) / (hi - lo) for value in values]
    if not higher_is_better:
        out = [1.0 - value for value in out]
    return out


def score_rows(rows: list[dict[str, object]]) -> None:
    rank = minmax([float(row["board_neutral_rankic_mean"]) for row in rows], True)
    net = minmax([float(row["mean_net_long_only_return"]) for row in rows], True)
    turnover = minmax([float(row["mean_turnover"]) for row in rows], False)
    drawdown = minmax([float(row["max_drawdown"]) for row in rows], True)
    risk = minmax([float(row["top_mean_risk_score"]) for row in rows], False)
    st_like = minmax([float(row["top_st_like_rate"]) for row in rows], False)
    for index, row in enumerate(rows):
        row["p47_composite_score"] = (
            0.45 * rank[index]
            + 0.25 * net[index]
            + 0.10 * turnover[index]
            + 0.10 * drawdown[index]
            + 0.07 * risk[index]
            + 0.03 * st_like[index]
        )


def safe_candidates(rows: list[dict[str, object]], args: argparse.Namespace) -> list[dict[str, object]]:
    global_rows = [row for row in rows if str(row["model"]) == "global_hgb"]
    if not global_rows:
        return []
    global_row = global_rows[0]
    max_risk = float(global_row["top_mean_risk_score"]) + args.risk_margin_over_global
    min_board_neutral = float(global_row["board_neutral_rankic_mean"])
    candidates: list[dict[str, object]] = []
    for row in rows:
        if float(row["board_neutral_rankic_mean"]) < min_board_neutral:
            continue
        if float(row["top_mean_risk_score"]) > max_risk:
            continue
        if float(row["top_low_liquidity_rate"]) > args.max_low_liquidity_rate:
            continue
        if float(row["top_low_price_rate"]) > args.max_low_price_rate:
            continue
        if float(row["top_st_like_rate"]) > args.max_st_like_rate:
            continue
        candidates.append(row)
    return candidates


def diff_against(row: dict[str, object], baseline: dict[str, object] | None, column: str) -> float:
    if baseline is None:
        return float("nan")
    return float(row[column]) - float(baseline[column])


def choose(rows: list[dict[str, object]], args: argparse.Namespace) -> list[dict[str, object]]:
    grouped: dict[int, list[dict[str, object]]] = defaultdict(list)
    for row in rows:
        grouped[int(row["horizon"])].append(row)
    selected: list[dict[str, object]] = []
    for horizon, horizon_rows in sorted(grouped.items()):
        score_rows(horizon_rows)
        global_row = next((row for row in horizon_rows if str(row["model"]) == "global_hgb"), None)
        rankic_leader = max(
            horizon_rows,
            key=lambda row: (float(row["board_neutral_rankic_mean"]), float(row["mean_net_long_only_return"])),
        )
        guarded = safe_candidates(horizon_rows, args)
        deployment = max(
            guarded or ([global_row] if global_row else horizon_rows),
            key=lambda row: float(row["p47_composite_score"]),
        )
        choices = [
            (
                "rankic_leader",
                rankic_leader,
                "highest rolling board-neutral RankIC; use for research-strength claim",
            ),
            (
                "deployment_guarded",
                deployment,
                "passes global-relative risk guard; use for demo and cautious final narrative",
            ),
        ]
        for decision_type, row, reason in choices:
            out = {
                "horizon": horizon,
                "decision_type": decision_type,
                "selected_model": row["model"],
                "selection_reason": reason,
                "p47_composite_score": float(row["p47_composite_score"]),
                "windows": row["windows"],
            }
            for column in METRIC_COLUMNS:
                out[column] = row[column]
                out[f"delta_vs_global_{column}"] = diff_against(row, global_row, column)
            selected.append(out)
    return selected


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
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = [
        "horizon",
        "decision_type",
        "selected_model",
        "board_neutral_rankic_mean",
        "mean_net_long_only_return",
        "mean_turnover",
        "max_drawdown",
        "top_mean_risk_score",
        "top_low_liquidity_rate",
        "top_low_price_rate",
        "top_st_like_rate",
    ]
    lines = [
        "# P47 Rolling-Aware Model Selector",
        "",
        "P47 separates two benchmark narratives from the same P46 rolling validation results.",
        "",
        "- `rankic_leader`: strongest rolling board-neutral RankIC model.",
        "- `deployment_guarded`: model that keeps the uplift while passing simple tradability/risk guards.",
        "",
        "## Selection",
        "",
        markdown_table(rows, columns),
        "",
        "## Reading Notes",
        "",
        "- A higher RankIC model is not automatically the deployment model.",
        "- The guarded model must not exceed the global baseline by more than the configured risk margin.",
        "- Large negative drawdown means the current portfolio simulation is still a research benchmark, not a trading system.",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    rows = read_summary(Path(args.summary))
    selected = choose(rows, args)
    write_csv(selected, Path(args.selection_output))
    write_report(selected, Path(args.report_output))
    print(f"Wrote {args.selection_output}")
    print(f"Wrote {args.report_output}")


if __name__ == "__main__":
    main()
