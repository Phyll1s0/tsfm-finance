#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]


RISK_COLUMNS = [
    "top_mean_risk_score",
    "top_low_liquidity_rate",
    "top_low_price_rate",
    "top_st_like_rate",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="P50 audit: check whether a single risk gate fixes price/ST risk but leaks liquidity risk."
    )
    parser.add_argument(
        "--sources",
        nargs="*",
        default=[
            f"p46_1000={PROJECT_ROOT / 'results' / 'metrics' / 'p46_rolling_summary.csv'}",
            f"p48_3000={PROJECT_ROOT / 'results' / 'metrics' / 'p48_lowmem_rolling_summary.csv'}",
        ],
    )
    parser.add_argument(
        "--output",
        default=str(PROJECT_ROOT / "results" / "metrics" / "p50_liquidity_guard_gap_audit.csv"),
    )
    parser.add_argument(
        "--report-output",
        default=str(PROJECT_ROOT / "results" / "metrics" / "p50_liquidity_guard_gap_report.md"),
    )
    return parser.parse_args()


def load_sources(source_specs: list[str]) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for spec in source_specs:
        label, path_text = spec.split("=", 1)
        path = Path(path_text)
        if not path.exists():
            continue
        with path.open("r", encoding="utf-8", newline="") as handle:
            for row in csv.DictReader(handle):
                row["source"] = label
                rows.append(row)
    if not rows:
        raise FileNotFoundError("No source summary CSVs found.")
    return rows


def as_float(row: dict[str, str], column: str) -> float:
    return float(row[column])


def one_row(group: list[dict[str, str]], source: str, horizon: int) -> dict[str, float | int | str | bool]:
    models = {row["model"]: row for row in group}
    guarded = models.get("risk_guarded_calibrated")
    weighted = models.get("risk_weighted_hgb")
    global_model = models.get("global_hgb")
    if guarded is None or weighted is None or global_model is None:
        return {}

    row: dict[str, float | int | str] = {
        "source": source,
        "horizon": int(horizon),
        "windows": max(int(float(row["windows"])) for row in group),
        "guarded_board_neutral_rankic": as_float(guarded, "board_neutral_rankic_mean"),
        "risk_weighted_board_neutral_rankic": as_float(weighted, "board_neutral_rankic_mean"),
        "global_board_neutral_rankic": as_float(global_model, "board_neutral_rankic_mean"),
        "guarded_net": as_float(guarded, "mean_net_long_only_return"),
        "risk_weighted_net": as_float(weighted, "mean_net_long_only_return"),
        "global_net": as_float(global_model, "mean_net_long_only_return"),
    }
    for column in RISK_COLUMNS:
        guarded_value = as_float(guarded, column)
        weighted_value = as_float(weighted, column)
        global_value = as_float(global_model, column)
        row[f"guarded_{column}"] = guarded_value
        row[f"risk_weighted_{column}"] = weighted_value
        row[f"global_{column}"] = global_value
        row[f"guarded_minus_risk_weighted_{column}"] = guarded_value - weighted_value
        row[f"guarded_minus_global_{column}"] = guarded_value - global_value

    row["rankic_cost_vs_risk_weighted"] = (
        row["guarded_board_neutral_rankic"] - row["risk_weighted_board_neutral_rankic"]
    )
    row["net_cost_vs_risk_weighted"] = row["guarded_net"] - row["risk_weighted_net"]
    row["liquidity_leak_vs_global"] = row["guarded_minus_global_top_low_liquidity_rate"]
    row["price_guard_gain_vs_global"] = -row["guarded_minus_global_top_low_price_rate"]
    row["st_guard_gain_vs_global"] = -row["guarded_minus_global_top_st_like_rate"]
    row["needs_liquidity_guard_v2"] = bool(
        row["liquidity_leak_vs_global"] > 0.05
        and row["price_guard_gain_vs_global"] > 0.01
        and row["st_guard_gain_vs_global"] > 0.01
    )
    return row


def build_audit(rows: list[dict[str, str]]) -> list[dict[str, float | int | str | bool]]:
    groups: dict[tuple[str, int], list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        groups[(row["source"], int(float(row["horizon"])))].append(row)
    audit = []
    for (source, horizon), group in groups.items():
        row = one_row(group, source, horizon)
        if row:
            audit.append(row)
    return sorted(audit, key=lambda row: (str(row["source"]), int(row["horizon"])))


def fmt(value: float) -> str:
    return f"{value:.6f}"


def write_report(audit: list[dict[str, float | int | str | bool]], output: Path) -> None:
    lines = [
        "# P50 Liquidity Guard Gap Audit",
        "",
        "目的：审计旧 `risk_guarded_calibrated` 是否把低价/ST-like 风险降下来了，却把低流动性风险推高。",
        "",
        "## Summary",
        "",
        "| source | horizon | windows | RankIC cost vs risk_weighted | net cost vs risk_weighted | liquidity leak vs global | price guard gain vs global | ST guard gain vs global | need v2 |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for row in audit:
        lines.append(
            "| "
            + " | ".join(
                [
                    str(row["source"]),
                    str(int(row["horizon"])),
                    str(int(row["windows"])),
                    fmt(float(row["rankic_cost_vs_risk_weighted"])),
                    fmt(float(row["net_cost_vs_risk_weighted"])),
                    fmt(float(row["liquidity_leak_vs_global"])),
                    fmt(float(row["price_guard_gain_vs_global"])),
                    fmt(float(row["st_guard_gain_vs_global"])),
                    "yes" if bool(row["needs_liquidity_guard_v2"]) else "no",
                ]
            )
            + " |"
        )

    needs = [row for row in audit if bool(row["needs_liquidity_guard_v2"])]
    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "- P49 的单一 risk gate 可以降低综合 top risk，并显著压低 low price / ST-like 暴露。",
            "- 但当 `liquidity leak vs global` 为正且较大时，它说明 guarded 排名可能把候选推向更低流动性的股票。",
            "- P50 下一步不应继续调大同一个 shrinkage，而应把 liquidity penalty 与 low price/ST penalty 分开做 validation 选择。",
        ]
    )
    if needs:
        flagged = ", ".join(f"{row['source']}/h{int(row['horizon'])}" for row in needs)
        lines.append(f"- 当前需要 liquidity guard v2 的切片：{flagged}。")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    rows = load_sources(args.sources)
    audit = build_audit(rows)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(audit[0].keys()) if audit else []
    with output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(audit)
    write_report(audit, Path(args.report_output))
    print(f"Wrote {output}")
    print(f"Wrote {args.report_output}")


if __name__ == "__main__":
    main()
