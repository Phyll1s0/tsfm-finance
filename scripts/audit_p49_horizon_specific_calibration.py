from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]

MODEL_NAMES = ["global_hgb", "risk_weighted_hgb", "risk_guarded_calibrated"]
WINDOW_ORDER = {
    "w2021": 1,
    "w2022": 2,
    "w2023": 3,
    "w2024": 4,
    "w2025_2026": 5,
}
METRICS = [
    "board_neutral_rankic_mean",
    "mean_net_long_only_return",
    "mean_turnover",
    "max_drawdown",
    "top_mean_risk_score",
    "top_low_price_rate",
    "top_st_like_rate",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="P49 horizon-specific walk-forward calibration audit."
    )
    parser.add_argument(
        "--inputs",
        nargs="+",
        default=[
            f"p46_1000={PROJECT_ROOT / 'results' / 'metrics' / 'p46_rolling_by_window.csv'}",
            f"p48_3000={PROJECT_ROOT / 'results' / 'metrics' / 'p48_lowmem_rolling_by_window.csv'}",
        ],
    )
    parser.add_argument("--min-history-windows", type=int, default=1)
    parser.add_argument(
        "--decision-output",
        default=str(PROJECT_ROOT / "results" / "metrics" / "p49_horizon_specific_calibration_decisions.csv"),
    )
    parser.add_argument(
        "--summary-output",
        default=str(PROJECT_ROOT / "results" / "metrics" / "p49_horizon_specific_calibration_summary.csv"),
    )
    parser.add_argument(
        "--report-output",
        default=str(PROJECT_ROOT / "results" / "metrics" / "p49_horizon_specific_calibration_report.md"),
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
            if row.get("model") not in MODEL_NAMES:
                continue
            clean: dict[str, object] = {"source": source, **row}
            clean["horizon"] = int(float(str(clean["horizon"])))
            clean["window_order"] = WINDOW_ORDER.get(str(clean["window_id"]), 999)
            for column in METRICS:
                if column in clean:
                    clean[column] = as_float(clean[column])
            rows.append(clean)
    return rows


def mean(values: list[float]) -> float:
    finite = [value for value in values if value == value]
    return sum(finite) / len(finite) if finite else float("nan")


def minmax_score(values: dict[str, float], higher_is_better: bool = True) -> dict[str, float]:
    finite = [value for value in values.values() if value == value]
    if len(finite) <= 1:
        out = {key: 0.0 for key in values}
    else:
        lo = min(finite)
        hi = max(finite)
        if abs(hi - lo) < 1e-12:
            out = {key: 0.0 for key in values}
        else:
            out = {
                key: 0.0 if value != value else (value - lo) / (hi - lo)
                for key, value in values.items()
            }
    if not higher_is_better:
        out = {key: 1.0 - value for key, value in out.items()}
    return out


def horizon_weights(horizon: int) -> dict[str, float]:
    if horizon <= 20:
        return {
            "rank": 0.38,
            "net": 0.18,
            "turnover": 0.14,
            "drawdown": 0.14,
            "risk": 0.12,
            "tail_risk": 0.04,
        }
    return {
        "rank": 0.32,
        "net": 0.24,
        "turnover": 0.10,
        "drawdown": 0.18,
        "risk": 0.12,
        "tail_risk": 0.04,
    }


def aggregate_model(history: list[dict[str, object]]) -> dict[str, dict[str, float]]:
    grouped: dict[str, list[dict[str, object]]] = defaultdict(list)
    for row in history:
        grouped[str(row["model"])].append(row)
    agg: dict[str, dict[str, float]] = {}
    for model in MODEL_NAMES:
        rows = grouped.get(model, [])
        if not rows:
            continue
        agg[model] = {
            metric: mean([as_float(row.get(metric)) for row in rows])
            for metric in METRICS
        }
    return agg


def choose_by_policy(agg: dict[str, dict[str, float]], horizon: int, policy: str) -> tuple[str, float]:
    if policy == "fixed_global":
        return "global_hgb", 0.0
    if policy == "fixed_risk_weighted":
        return "risk_weighted_hgb", 0.0
    if policy == "fixed_guarded":
        return "risk_guarded_calibrated", 0.0
    if policy == "rankic_only":
        model = max(agg, key=lambda name: agg[name]["board_neutral_rankic_mean"])
        return model, agg[model]["board_neutral_rankic_mean"]

    rank = minmax_score({name: row["board_neutral_rankic_mean"] for name, row in agg.items()}, True)
    net = minmax_score({name: row["mean_net_long_only_return"] for name, row in agg.items()}, True)
    turnover = minmax_score({name: row["mean_turnover"] for name, row in agg.items()}, False)
    drawdown = minmax_score({name: row["max_drawdown"] for name, row in agg.items()}, True)
    risk = minmax_score({name: row["top_mean_risk_score"] for name, row in agg.items()}, False)
    tail_risk = minmax_score(
        {
            name: row["top_low_price_rate"] + row["top_st_like_rate"]
            for name, row in agg.items()
        },
        False,
    )
    weights = horizon_weights(horizon)
    scores = {
        name: (
            weights["rank"] * rank[name]
            + weights["net"] * net[name]
            + weights["turnover"] * turnover[name]
            + weights["drawdown"] * drawdown[name]
            + weights["risk"] * risk[name]
            + weights["tail_risk"] * tail_risk[name]
        )
        for name in agg
    }
    model = max(scores, key=scores.get)
    return model, scores[model]


def build_decisions(rows: list[dict[str, object]], min_history_windows: int) -> list[dict[str, object]]:
    grouped: dict[tuple[str, int], list[dict[str, object]]] = defaultdict(list)
    for row in rows:
        grouped[(str(row["source"]), int(row["horizon"]))].append(row)
    decisions: list[dict[str, object]] = []
    policies = [
        "fixed_global",
        "fixed_risk_weighted",
        "fixed_guarded",
        "rankic_only",
        "horizon_specific_calibrated",
    ]
    for (source, horizon), group in sorted(grouped.items()):
        windows = sorted({str(row["window_id"]) for row in group}, key=lambda item: WINDOW_ORDER.get(item, 999))
        by_window_model = {
            (str(row["window_id"]), str(row["model"])): row
            for row in group
        }
        for index, window_id in enumerate(windows):
            if index < min_history_windows:
                continue
            history_windows = set(windows[:index])
            history = [row for row in group if str(row["window_id"]) in history_windows]
            agg = aggregate_model(history)
            if not agg:
                continue
            for policy in policies:
                selected_model, calibration_score = choose_by_policy(agg, horizon, policy)
                eval_row = by_window_model.get((window_id, selected_model))
                if not eval_row:
                    continue
                out = {
                    "source": source,
                    "horizon": horizon,
                    "policy": policy,
                    "test_window": window_id,
                    "history_windows": ",".join(windows[:index]),
                    "selected_model": selected_model,
                    "calibration_score": calibration_score,
                }
                for metric in METRICS:
                    out[metric] = eval_row.get(metric, "")
                decisions.append(out)
    return decisions


def summarize(decisions: list[dict[str, object]]) -> list[dict[str, object]]:
    grouped: dict[tuple[str, int, str], list[dict[str, object]]] = defaultdict(list)
    for row in decisions:
        grouped[(str(row["source"]), int(row["horizon"]), str(row["policy"]))].append(row)
    summary: list[dict[str, object]] = []
    for (source, horizon, policy), rows in sorted(grouped.items()):
        summary.append(
            {
                "source": source,
                "horizon": horizon,
                "policy": policy,
                "test_windows": len(rows),
                "selected_models": ";".join(str(row["selected_model"]) for row in rows),
                "mean_board_neutral_rankic": mean([as_float(row["board_neutral_rankic_mean"]) for row in rows]),
                "mean_net_long_only_return": mean([as_float(row["mean_net_long_only_return"]) for row in rows]),
                "mean_turnover": mean([as_float(row["mean_turnover"]) for row in rows]),
                "mean_max_drawdown": mean([as_float(row["max_drawdown"]) for row in rows]),
                "mean_top_risk": mean([as_float(row["top_mean_risk_score"]) for row in rows]),
                "mean_tail_risk": mean(
                    [
                        as_float(row["top_low_price_rate"]) + as_float(row["top_st_like_rate"])
                        for row in rows
                    ]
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


def write_report(summary: list[dict[str, object]], decisions: list[dict[str, object]], path: Path) -> None:
    summary_columns = [
        "source",
        "horizon",
        "policy",
        "test_windows",
        "selected_models",
        "mean_board_neutral_rankic",
        "mean_net_long_only_return",
        "mean_turnover",
        "mean_max_drawdown",
        "mean_top_risk",
        "mean_tail_risk",
    ]
    decision_columns = [
        "source",
        "horizon",
        "policy",
        "test_window",
        "history_windows",
        "selected_model",
        "board_neutral_rankic_mean",
        "mean_net_long_only_return",
        "mean_turnover",
        "top_mean_risk_score",
    ]
    lines = [
        "# P49 Horizon-specific Calibration Audit",
        "",
        "目的：分别对 h20/h30 做 walk-forward model calibration，避免把同一套选择规则无差别套到所有周期。",
        "",
        "## Summary",
        "",
        markdown_table(summary, summary_columns) if summary else "No summary.",
        "",
        "## Decision Preview",
        "",
        markdown_table(decisions[:30], decision_columns) if decisions else "No decisions.",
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
    decisions = build_decisions(rows, args.min_history_windows)
    summary = summarize(decisions)
    write_csv(decisions, Path(args.decision_output))
    write_csv(summary, Path(args.summary_output))
    write_report(summary, decisions, Path(args.report_output))
    print(f"Wrote {args.decision_output}")
    print(f"Wrote {args.summary_output}")
    print(f"Wrote {args.report_output}")


if __name__ == "__main__":
    main()
