from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="P49 top-k stability and turnover penalty audit.")
    parser.add_argument(
        "--inputs",
        nargs="+",
        default=[
            f"p46_1000={PROJECT_ROOT / 'results' / 'metrics' / 'p46_rolling_portfolio_by_date.csv'}",
            f"p48_3000={PROJECT_ROOT / 'results' / 'metrics' / 'p48_lowmem_rolling_portfolio_by_date.csv'}",
        ],
    )
    parser.add_argument("--extra-turnover-cost-bps", type=float, default=10.0)
    parser.add_argument(
        "--summary-output",
        default=str(PROJECT_ROOT / "results" / "metrics" / "p49_topk_stability_summary.csv"),
    )
    parser.add_argument(
        "--selection-output",
        default=str(PROJECT_ROOT / "results" / "metrics" / "p49_topk_stability_selection.csv"),
    )
    parser.add_argument(
        "--report-output",
        default=str(PROJECT_ROOT / "results" / "metrics" / "p49_topk_stability_report.md"),
    )
    return parser.parse_args()


def parse_input(value: str) -> tuple[str, Path]:
    if "=" not in value:
        path = Path(value)
        return path.stem, path
    source, path = value.split("=", 1)
    return source, Path(path)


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


def read_rows(source: str, path: Path) -> list[dict[str, object]]:
    if not path.exists():
        return []
    rows: list[dict[str, object]] = []
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            clean: dict[str, object] = {"source": source, **row}
            clean["horizon"] = int(float(str(clean["horizon"])))
            for column in ["turnover", "net_long_only_return", "top_minus_bottom_return", "long_only_return"]:
                if column in clean:
                    clean[column] = as_float(clean[column])
            rows.append(clean)
    return rows


def quantile(values: list[float], q: float) -> float:
    finite = sorted(value for value in values if value == value)
    if not finite:
        return float("nan")
    if len(finite) == 1:
        return finite[0]
    position = (len(finite) - 1) * q
    lower = int(position)
    upper = min(lower + 1, len(finite) - 1)
    weight = position - lower
    return finite[lower] * (1.0 - weight) + finite[upper] * weight


def mean(values: list[float]) -> float:
    finite = [value for value in values if value == value]
    return sum(finite) / len(finite) if finite else float("nan")


def summarize(rows: list[dict[str, object]], extra_turnover_cost_bps: float) -> list[dict[str, object]]:
    grouped: dict[tuple[str, int, str], list[dict[str, object]]] = defaultdict(list)
    for row in rows:
        grouped[(str(row["source"]), int(row["horizon"]), str(row["model"]))].append(row)
    cost = extra_turnover_cost_bps / 10_000.0
    summary: list[dict[str, object]] = []
    for (source, horizon, model), group in sorted(grouped.items()):
        turnover = [float(row["turnover"]) for row in group]
        net = [float(row["net_long_only_return"]) for row in group]
        spread = [float(row["top_minus_bottom_return"]) for row in group]
        mean_turnover = mean(turnover)
        summary.append(
            {
                "source": source,
                "horizon": horizon,
                "model": model,
                "dates": len(group),
                "mean_turnover": mean_turnover,
                "median_turnover": quantile(turnover, 0.50),
                "p95_turnover": quantile(turnover, 0.95),
                "high_turnover_rate_gt_0p8": mean([1.0 if value > 0.8 else 0.0 for value in turnover]),
                "mean_topk_overlap": 1.0 - mean_turnover if mean_turnover == mean_turnover else float("nan"),
                "mean_net_long_only_return": mean(net),
                "mean_top_minus_bottom_return": mean(spread),
                "extra_turnover_penalized_net": mean(net) - cost * mean_turnover,
            }
        )
    return summary


def select(summary: list[dict[str, object]]) -> list[dict[str, object]]:
    grouped: dict[tuple[str, int], list[dict[str, object]]] = defaultdict(list)
    for row in summary:
        grouped[(str(row["source"]), int(row["horizon"]))].append(row)
    selected: list[dict[str, object]] = []
    for (source, horizon), rows in sorted(grouped.items()):
        best = max(rows, key=lambda row: float(row["extra_turnover_penalized_net"]))
        selected.append(
            {
                "source": source,
                "horizon": horizon,
                "selected_model": best["model"],
                "extra_turnover_penalized_net": best["extra_turnover_penalized_net"],
                "mean_turnover": best["mean_turnover"],
                "p95_turnover": best["p95_turnover"],
                "mean_topk_overlap": best["mean_topk_overlap"],
            }
        )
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


def write_report(summary: list[dict[str, object]], selection: list[dict[str, object]], path: Path) -> None:
    summary_columns = [
        "source",
        "horizon",
        "model",
        "dates",
        "mean_turnover",
        "p95_turnover",
        "high_turnover_rate_gt_0p8",
        "mean_topk_overlap",
        "mean_net_long_only_return",
        "extra_turnover_penalized_net",
    ]
    selection_columns = [
        "source",
        "horizon",
        "selected_model",
        "extra_turnover_penalized_net",
        "mean_turnover",
        "p95_turnover",
        "mean_topk_overlap",
    ]
    lines = [
        "# P49 Top-k Stability Audit",
        "",
        "目的：把候选组合的换手和 top-k 稳定性纳入 selector，而不只看 RankIC。",
        "",
        "## Extra-turnover Penalized Selection",
        "",
        markdown_table(selection, selection_columns) if selection else "No selection.",
        "",
        "## Summary",
        "",
        markdown_table(summary, summary_columns) if summary else "No summary.",
        "",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    rows: list[dict[str, object]] = []
    for value in args.inputs:
        source, path = parse_input(value)
        rows.extend(read_rows(source, path))
    summary = summarize(rows, args.extra_turnover_cost_bps)
    selection = select(summary)
    write_csv(summary, Path(args.summary_output))
    write_csv(selection, Path(args.selection_output))
    write_report(summary, selection, Path(args.report_output))
    print(f"Wrote {args.summary_output}")
    print(f"Wrote {args.selection_output}")
    print(f"Wrote {args.report_output}")


if __name__ == "__main__":
    main()
