#!/usr/bin/env python3
"""Build a benchmark-driven horizon selector from P15/P16/P18 results."""

from __future__ import annotations

import csv
import math
import re
import statistics
from collections import defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
METRICS = ROOT / "results" / "metrics"

P16_AGGREGATE = METRICS / "p16_vs_p15_context20_aggregate.csv"
P18_PATTERN = "p18_probabilistic_theme_tsmixer_personal_watchlist_etf_full_ctx20_dm128_b4_*_rankic_summary.csv"

OUT_CANDIDATES = METRICS / "p18b_benchmark_driven_selector_candidates.csv"
OUT_SELECTION = METRICS / "p18b_benchmark_driven_selector_selection.csv"
OUT_REPORT = METRICS / "p18b_benchmark_driven_selector_report.md"


def fnum(value: str | None) -> float:
    if value is None or value == "":
        return math.nan
    try:
        return float(value)
    except ValueError:
        return math.nan


def mean(values: list[float]) -> float:
    values = [v for v in values if not math.isnan(v)]
    return statistics.fmean(values) if values else math.nan


def pstdev(values: list[float]) -> float:
    values = [v for v in values if not math.isnan(v)]
    return statistics.pstdev(values) if len(values) > 1 else 0.0


def fmt(value: float, digits: int = 6) -> str:
    if value is None or math.isnan(value):
        return ""
    return f"{value:.{digits}f}"


def pct(value: float) -> str:
    if value is None or math.isnan(value):
        return ""
    return f"{value * 100:.2f}%"


def markdown_table(rows: list[dict[str, object]], columns: list[str]) -> str:
    if not rows:
        return ""
    header = "| " + " | ".join(columns) + " |"
    sep = "| " + " | ".join(["---"] * len(columns)) + " |"
    body = []
    for row in rows:
        body.append("| " + " | ".join(str(row.get(col, "")) for col in columns) + " |")
    return "\n".join([header, sep, *body])


def load_p15_p16_candidates() -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    with P16_AGGREGATE.open(newline="") as f:
        for row in csv.DictReader(f):
            family = row["family"]
            horizon = int(float(row["horizon"]))
            rows.append(
                {
                    "benchmark_card": "Card C",
                    "family": family,
                    "candidate": family,
                    "horizon": horizon,
                    "config": "context20; seeds=7,42,2026",
                    "head": "return",
                    "mean_rankic": fnum(row["rankic_mean_rank_ic_mean"]),
                    "std_rankic": fnum(row["rankic_mean_rank_ic_std"]),
                    "seed_count": int(float(row["rankic_mean_rank_ic_count"])),
                    "positive_rate": fnum(row["rankic_positive_rank_ic_rate_mean"]),
                    "long_short": fnum(row["rankic_mean_long_short_spread_mean"]),
                    "direction_acc": fnum(row["directional_accuracy_mean"]),
                    "source": str(P16_AGGREGATE.relative_to(ROOT)),
                }
            )
    return rows


def p18_head_from_model(model: str) -> str:
    if "pred_bin_confidence_score" in model:
        return "prob_conf"
    if "pred_bin_score" in model:
        return "prob"
    return "return"


def load_p18_candidates() -> list[dict[str, object]]:
    grouped: dict[tuple[str, str, str, int], dict[str, list[float]]] = defaultdict(
        lambda: defaultdict(list)
    )
    files = sorted(METRICS.glob(P18_PATTERN))
    for path in files:
        match = re.search(r"_ce([^_]+)_pw([^_]+)_seed(\d+)_rankic_summary\.csv$", path.name)
        if not match:
            continue
        ce, pw, seed = match.groups()
        with path.open(newline="") as f:
            for row in csv.DictReader(f):
                model = row.get("model", "")
                if "zero_return" in model or "train_val_mean_return" in model:
                    continue
                horizon_match = re.search(r"_h(\d+)$", model)
                if not horizon_match:
                    continue
                horizon = int(horizon_match.group(1))
                head = p18_head_from_model(model)
                key = (ce, pw, head, horizon)
                grouped[key]["mean_rankic"].append(fnum(row.get("mean_rank_ic")))
                grouped[key]["positive_rate"].append(fnum(row.get("positive_rank_ic_rate")))
                grouped[key]["long_short"].append(fnum(row.get("mean_long_short_spread")))
                grouped[key]["direction_acc"].append(fnum(row.get("mean_directional_accuracy")))
                grouped[key]["seed"].append(float(seed))

    rows: list[dict[str, object]] = []
    for (ce, pw, head, horizon), values in sorted(grouped.items()):
        rankics = values["mean_rankic"]
        rows.append(
            {
                "benchmark_card": "Card C",
                "family": "P18 probabilistic auxiliary",
                "candidate": f"P18 ce={ce} pw={pw} {head}",
                "horizon": horizon,
                "config": f"context20; ce={ce}; pw={pw}; head={head}; seeds=7,42,2026",
                "head": head,
                "mean_rankic": mean(rankics),
                "std_rankic": pstdev(rankics),
                "seed_count": len(rankics),
                "positive_rate": mean(values["positive_rate"]),
                "long_short": mean(values["long_short"]),
                "direction_acc": mean(values["direction_acc"]),
                "source": "results/metrics/" + P18_PATTERN,
            }
        )
    return rows


def rank_key(row: dict[str, object]) -> tuple[float, float, float]:
    """Primary Card C decision: mean RankIC, then positive rate, then long-short."""
    return (
        float(row["mean_rankic"]),
        float(row["positive_rate"]),
        float(row["long_short"]),
    )


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    fieldnames = [
        "benchmark_card",
        "family",
        "candidate",
        "horizon",
        "config",
        "head",
        "mean_rankic",
        "std_rankic",
        "seed_count",
        "positive_rate",
        "long_short",
        "direction_acc",
        "source",
        "selection_reason",
    ]
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in fieldnames})


def display_rows(rows: list[dict[str, object]]) -> list[dict[str, str]]:
    out = []
    for row in rows:
        out.append(
            {
                "horizon": f"h{row['horizon']}",
                "candidate": str(row["candidate"]),
                "mean RankIC": fmt(float(row["mean_rankic"])),
                "std": fmt(float(row["std_rankic"])),
                "positive rate": pct(float(row["positive_rate"])),
                "long-short": fmt(float(row["long_short"])),
                "direction acc": pct(float(row["direction_acc"])),
                "reason": str(row.get("selection_reason", "")),
            }
        )
    return out


def main() -> None:
    candidates = load_p15_p16_candidates() + load_p18_candidates()
    candidates = [row for row in candidates if int(row["seed_count"]) >= 3]

    selection: list[dict[str, object]] = []
    for horizon in sorted({int(row["horizon"]) for row in candidates}):
        horizon_rows = [row for row in candidates if int(row["horizon"]) == horizon]
        best = max(horizon_rows, key=rank_key).copy()
        best["selection_reason"] = "max multi-seed mean RankIC on Card C"
        selection.append(best)

    for row in candidates:
        row.setdefault("selection_reason", "")

    write_csv(OUT_CANDIDATES, candidates)
    write_csv(OUT_SELECTION, selection)

    by_family: dict[str, list[dict[str, object]]] = defaultdict(list)
    for row in candidates:
        if row["family"] in {
            "P15 plain TSMixer",
            "P16 theme residual TSMixer",
            "P18 probabilistic auxiliary",
        }:
            by_family[str(row["family"])].append(row)

    family_summary = []
    for family, rows in sorted(by_family.items()):
        # For P18, show only the best candidate per horizon before macro averaging.
        best_per_horizon = []
        for horizon in sorted({int(row["horizon"]) for row in rows}):
            best_per_horizon.append(max([row for row in rows if int(row["horizon"]) == horizon], key=rank_key))
        family_summary.append(
            {
                "family": family,
                "macro mean RankIC": fmt(mean([float(row["mean_rankic"]) for row in best_per_horizon])),
                "h5": fmt(float(next(row["mean_rankic"] for row in best_per_horizon if int(row["horizon"]) == 5))),
                "h20": fmt(float(next(row["mean_rankic"] for row in best_per_horizon if int(row["horizon"]) == 20))),
                "h30": fmt(float(next(row["mean_rankic"] for row in best_per_horizon if int(row["horizon"]) == 30))),
            }
        )

    selector_macro = mean([float(row["mean_rankic"]) for row in selection])
    p15_macro = next(float(row["macro mean RankIC"]) for row in family_summary if row["family"] == "P15 plain TSMixer")
    p16_macro = next(float(row["macro mean RankIC"]) for row in family_summary if row["family"] == "P16 theme residual TSMixer")

    report = [
        "# P18b Benchmark-Driven Horizon Selector",
        "",
        "Generated: 2026-06-03",
        "",
        "## Protocol",
        "",
        "This selector optimizes Card C from the standard benchmark protocol.",
        "Decision rule: choose the candidate with the highest multi-seed mean RankIC for each horizon.",
        "Single-seed best scores are not eligible as selection evidence.",
        "",
        "## Selected Heads",
        "",
        markdown_table(
            display_rows(selection),
            ["horizon", "candidate", "mean RankIC", "std", "positive rate", "long-short", "direction acc", "reason"],
        ),
        "",
        "## Family-Level Macro View",
        "",
        markdown_table(family_summary, ["family", "macro mean RankIC", "h5", "h20", "h30"]),
        "",
        "## Selector Lift",
        "",
        markdown_table(
            [
                {
                    "selector": "P18b horizon selector",
                    "macro mean RankIC": fmt(selector_macro),
                    "lift vs P15": fmt(selector_macro - p15_macro),
                    "lift vs P16": fmt(selector_macro - p16_macro),
                }
            ],
            ["selector", "macro mean RankIC", "lift vs P15", "lift vs P16"],
        ),
        "",
        "## Interpretation",
        "",
        "```text",
        "1. P18b is not a newly trained foundation model; it is a benchmark-driven selector.",
        "2. It improves the Card C macro mean by using P15 for h5/h30 and P18 for h20.",
        "3. This is the baseline that P19/P20 must beat under the same benchmark cards.",
        "4. Card D audits are still required before claiming financial robustness.",
        "```",
        "",
        "## Saved Files",
        "",
        f"- `{OUT_CANDIDATES.relative_to(ROOT)}`",
        f"- `{OUT_SELECTION.relative_to(ROOT)}`",
        f"- `{OUT_REPORT.relative_to(ROOT)}`",
    ]
    OUT_REPORT.write_text("\n".join(report) + "\n")
    print(f"Saved candidates: {OUT_CANDIDATES}")
    print(f"Saved selection: {OUT_SELECTION}")
    print(f"Saved report: {OUT_REPORT}")
    print(markdown_table(display_rows(selection), ["horizon", "candidate", "mean RankIC", "std", "positive rate", "long-short", "direction acc", "reason"]))


if __name__ == "__main__":
    main()
