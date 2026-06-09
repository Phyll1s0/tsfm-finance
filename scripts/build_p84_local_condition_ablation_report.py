#!/usr/bin/env python3
"""Compare local P83 no-condition MoE and P84 industry-conditioned MoE."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
METRICS = ROOT / "results" / "metrics"

P83_PREFIX = "p83_patchtst_moe_from_p60_local_realdata_p60init_nocond_smoke"
P84_PREFIX = "p84_local_realdata_personal_watchlist_p60init_theme_smoke"
CSV_OUT = METRICS / "p84_local_condition_ablation.csv"
REPORT_OUT = METRICS / "p84_local_condition_ablation_report.md"


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def parse_float(value: str | None) -> float | None:
    if value is None or value == "":
        return None
    try:
        return float(value)
    except ValueError:
        return None


def fmt(value: Any) -> str:
    if value is None or value == "":
        return "pending"
    if isinstance(value, float):
        return f"{value:.6f}"
    try:
        return f"{float(value):.6f}"
    except (TypeError, ValueError):
        return str(value)


def load_rankic(prefix: str) -> dict[tuple[str, int], float]:
    out: dict[tuple[str, int], float] = {}
    for row in read_csv(METRICS / f"{prefix}_rankic_summary.csv"):
        try:
            horizon = int(float(row.get("horizon", "")))
        except ValueError:
            continue
        value = parse_float(row.get("mean_rankic"))
        if value is not None:
            out[(row.get("split", ""), horizon)] = value
    return out


def load_summary(prefix: str) -> dict[tuple[str, int], dict[str, str]]:
    out: dict[tuple[str, int], dict[str, str]] = {}
    for row in read_csv(METRICS / f"{prefix}_summary.csv"):
        try:
            horizon = int(float(row.get("horizon", "")))
        except ValueError:
            continue
        out[(row.get("split", ""), horizon)] = row
    return out


def comparison_rows() -> list[dict[str, Any]]:
    p83_rankic = load_rankic(P83_PREFIX)
    p84_rankic = load_rankic(P84_PREFIX)
    p83_summary = load_summary(P83_PREFIX)
    p84_summary = load_summary(P84_PREFIX)
    rows: list[dict[str, Any]] = []
    for split in ("val", "test"):
        for horizon in (5, 20, 30):
            p83 = p83_rankic.get((split, horizon))
            p84 = p84_rankic.get((split, horizon))
            p83_meta = p83_summary.get((split, horizon), {})
            p84_meta = p84_summary.get((split, horizon), {})
            rows.append(
                {
                    "split": split,
                    "horizon": horizon,
                    "p83_nocond_rankic": p83,
                    "p84_conditioned_rankic": p84,
                    "delta_p84_minus_p83": None if p83 is None or p84 is None else p84 - p83,
                    "p83_gate_entropy": parse_float(p83_meta.get("mean_gate_entropy")),
                    "p84_gate_entropy": parse_float(p84_meta.get("mean_gate_entropy")),
                    "p83_sample_count": p83_meta.get("sample_count", ""),
                    "p84_sample_count": p84_meta.get("sample_count", ""),
                }
            )
    return rows


def top_gate_separation_rows() -> list[dict[str, str]]:
    rows = [
        row
        for row in read_csv(METRICS / "p82_gate_condition_audit_separation.csv")
        if row.get("run_id") == P84_PREFIX
    ]
    rows.sort(key=lambda row: float(row.get("spread") or 0.0), reverse=True)
    return rows[:12]


def write_csv(rows: list[dict[str, Any]]) -> None:
    CSV_OUT.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "split",
        "horizon",
        "p83_nocond_rankic",
        "p84_conditioned_rankic",
        "delta_p84_minus_p83",
        "p83_gate_entropy",
        "p84_gate_entropy",
        "p83_sample_count",
        "p84_sample_count",
    ]
    with CSV_OUT.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def markdown_table(rows: list[dict[str, Any]], columns: list[str]) -> str:
    if not rows:
        return "pending"
    lines = ["| " + " | ".join(columns) + " |", "|" + "|".join(["---"] * len(columns)) + "|"]
    for row in rows:
        lines.append("| " + " | ".join(fmt(row.get(column)) for column in columns) + " |")
    return "\n".join(lines)


def interpretation(rows: list[dict[str, Any]]) -> list[str]:
    test_rows = [row for row in rows if row["split"] == "test" and isinstance(row.get("delta_p84_minus_p83"), float)]
    if not test_rows:
        return ["- Local ablation is pending because P83/P84 paired summaries are incomplete."]
    positive = [row for row in test_rows if float(row["delta_p84_minus_p83"]) > 0]
    negative = [row for row in test_rows if float(row["delta_p84_minus_p83"]) < 0]
    macro_delta = sum(float(row["delta_p84_minus_p83"]) for row in test_rows) / len(test_rows)
    lines = [
        f"- Local debug macro delta P84-conditioned minus P83-no-condition: {macro_delta:.6f}.",
        f"- Positive horizons: {len(positive)}/{len(test_rows)}; negative horizons: {len(negative)}/{len(test_rows)}.",
    ]
    if macro_delta > 0:
        lines.append("- This supports continuing the industry/theme-conditioned route, but only as smoke evidence until all-A results exist.")
    else:
        lines.append("- This warns that condition embeddings may not help on the local watchlist smoke; official all-A is still needed before dropping the idea.")
    return lines


def write_report(rows: list[dict[str, Any]]) -> None:
    gate_rows = top_gate_separation_rows()
    lines = [
        "# P84 Local Condition Ablation Report",
        "",
        "Scope: local personal-watchlist K-line smoke only. This is a debugging comparison between P83 no-condition MoE and P84 industry/theme-conditioned MoE, not the official all-A benchmark.",
        "",
        "## RankIC Delta",
        "",
        markdown_table(
            rows,
            [
                "split",
                "horizon",
                "p83_nocond_rankic",
                "p84_conditioned_rankic",
                "delta_p84_minus_p83",
                "p83_gate_entropy",
                "p84_gate_entropy",
                "p83_sample_count",
                "p84_sample_count",
            ],
        ),
        "",
        "## Interpretation",
        "",
        *interpretation(rows),
        "",
        "## P84 Top Local Gate Separation",
        "",
        markdown_table(
            gate_rows,
            [
                "horizon",
                "condition_column",
                "expert",
                "min_condition",
                "min_mean_gate",
                "max_condition",
                "max_mean_gate",
                "spread",
            ],
        ),
        "",
        "## Claim Boundary",
        "",
        "- Can claim: the local ablation pipeline can compare no-condition and industry-conditioned Transformer-MoE under the same watchlist smoke protocol.",
        "- Cannot claim: P84 beats P83/P60 on all-A. That requires remote all-A feature files and official summaries.",
        "",
    ]
    REPORT_OUT.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    rows = comparison_rows()
    write_csv(rows)
    write_report(rows)
    print(REPORT_OUT)


if __name__ == "__main__":
    main()
