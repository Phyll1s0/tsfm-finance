from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]


METRICS = [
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
        description="P49 audit of validation-learned risk gate shrinkage thresholds."
    )
    parser.add_argument(
        "--inputs",
        nargs="+",
        default=[
            f"p46_1000={PROJECT_ROOT / 'results' / 'metrics' / 'p46_rolling_by_window.csv'}",
            f"p48_3000={PROJECT_ROOT / 'results' / 'metrics' / 'p48_lowmem_rolling_by_window.csv'}",
        ],
        help="Pairs like source=path.csv.",
    )
    parser.add_argument(
        "--detail-output",
        default=str(PROJECT_ROOT / "results" / "metrics" / "p49_risk_gate_threshold_audit.csv"),
    )
    parser.add_argument(
        "--summary-output",
        default=str(PROJECT_ROOT / "results" / "metrics" / "p49_risk_gate_threshold_summary.csv"),
    )
    parser.add_argument(
        "--report-output",
        default=str(PROJECT_ROOT / "results" / "metrics" / "p49_risk_gate_threshold_report.md"),
    )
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


def parse_input(value: str) -> tuple[str, Path]:
    if "=" not in value:
        path = Path(value)
        return path.stem, path
    source, path = value.split("=", 1)
    return source, Path(path)


def read_rows(source: str, path: Path) -> list[dict[str, object]]:
    if not path.exists():
        return []
    rows: list[dict[str, object]] = []
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            clean: dict[str, object] = {"source": source, **row}
            clean["horizon"] = int(float(str(clean["horizon"])))
            for column in METRICS + ["selected_guard_shrinkage"]:
                if column in clean:
                    clean[column] = as_float(clean[column])
            rows.append(clean)
    return rows


def row_key(row: dict[str, object]) -> tuple[str, str, int]:
    return str(row["source"]), str(row["window_id"]), int(row["horizon"])


def build_detail(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    grouped: dict[tuple[str, str, int], dict[str, dict[str, object]]] = defaultdict(dict)
    for row in rows:
        grouped[row_key(row)][str(row["model"])] = row
    detail: list[dict[str, object]] = []
    for (source, window_id, horizon), model_rows in sorted(grouped.items()):
        global_row = model_rows.get("global_hgb")
        risk_row = model_rows.get("risk_weighted_hgb")
        guarded_row = model_rows.get("risk_guarded_calibrated")
        if not global_row or not risk_row or not guarded_row:
            continue
        out: dict[str, object] = {
            "source": source,
            "window_id": window_id,
            "horizon": horizon,
            "selected_guard_shrinkage": guarded_row.get("selected_guard_shrinkage", ""),
        }
        for metric in METRICS:
            out[f"global_{metric}"] = global_row.get(metric, "")
            out[f"risk_weighted_{metric}"] = risk_row.get(metric, "")
            out[f"guarded_{metric}"] = guarded_row.get(metric, "")
            out[f"guarded_minus_risk_weighted_{metric}"] = as_float(guarded_row.get(metric)) - as_float(risk_row.get(metric))
            out[f"guarded_minus_global_{metric}"] = as_float(guarded_row.get(metric)) - as_float(global_row.get(metric))
        detail.append(out)
    return detail


def mean(values: list[float]) -> float:
    finite = [value for value in values if value == value]
    return sum(finite) / len(finite) if finite else float("nan")


def summarize(detail: list[dict[str, object]]) -> list[dict[str, object]]:
    grouped: dict[tuple[str, int], list[dict[str, object]]] = defaultdict(list)
    for row in detail:
        grouped[(str(row["source"]), int(row["horizon"]))].append(row)
    summary: list[dict[str, object]] = []
    for (source, horizon), rows in sorted(grouped.items()):
        summary.append(
            {
                "source": source,
                "horizon": horizon,
                "windows": len(rows),
                "mean_selected_guard_shrinkage": mean([as_float(row["selected_guard_shrinkage"]) for row in rows]),
                "mean_guarded_minus_risk_weighted_board_neutral_rankic": mean(
                    [as_float(row["guarded_minus_risk_weighted_board_neutral_rankic_mean"]) for row in rows]
                ),
                "mean_guarded_minus_risk_weighted_net": mean(
                    [as_float(row["guarded_minus_risk_weighted_mean_net_long_only_return"]) for row in rows]
                ),
                "mean_guarded_minus_risk_weighted_turnover": mean(
                    [as_float(row["guarded_minus_risk_weighted_mean_turnover"]) for row in rows]
                ),
                "mean_guarded_minus_risk_weighted_top_risk": mean(
                    [as_float(row["guarded_minus_risk_weighted_top_mean_risk_score"]) for row in rows]
                ),
                "mean_guarded_minus_global_board_neutral_rankic": mean(
                    [as_float(row["guarded_minus_global_board_neutral_rankic_mean"]) for row in rows]
                ),
                "mean_guarded_minus_global_top_risk": mean(
                    [as_float(row["guarded_minus_global_top_mean_risk_score"]) for row in rows]
                ),
            }
        )
    return summary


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


def write_report(summary: list[dict[str, object]], detail: list[dict[str, object]], path: Path) -> None:
    summary_columns = [
        "source",
        "horizon",
        "windows",
        "mean_selected_guard_shrinkage",
        "mean_guarded_minus_risk_weighted_board_neutral_rankic",
        "mean_guarded_minus_risk_weighted_net",
        "mean_guarded_minus_risk_weighted_turnover",
        "mean_guarded_minus_risk_weighted_top_risk",
        "mean_guarded_minus_global_board_neutral_rankic",
        "mean_guarded_minus_global_top_risk",
    ]
    detail_columns = [
        "source",
        "window_id",
        "horizon",
        "selected_guard_shrinkage",
        "guarded_minus_risk_weighted_board_neutral_rankic_mean",
        "guarded_minus_risk_weighted_mean_net_long_only_return",
        "guarded_minus_risk_weighted_top_mean_risk_score",
        "guarded_minus_global_board_neutral_rankic_mean",
        "guarded_minus_global_top_mean_risk_score",
    ]
    lines = [
        "# P49 Risk Gate Threshold Audit",
        "",
        "目的：把 P46/P48 中由 validation window 自动选择的 risk gate shrinkage 显式记录出来。",
        "",
        "## Summary",
        "",
        markdown_table(summary, summary_columns) if summary else "No summary.",
        "",
        "## Detail Preview",
        "",
        markdown_table(detail[:20], detail_columns) if detail else "No detail.",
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
    detail = build_detail(rows)
    summary = summarize(detail)
    write_csv(detail, Path(args.detail_output))
    write_csv(summary, Path(args.summary_output))
    write_report(summary, detail, Path(args.report_output))
    print(f"Wrote {args.detail_output}")
    print(f"Wrote {args.summary_output}")
    print(f"Wrote {args.report_output}")


if __name__ == "__main__":
    main()
