from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from dataclasses import dataclass
from datetime import date
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
HORIZONS = [1, 5, 20, 30]
SCORE_WEIGHTS = {1: 0.25, 5: 0.50, 20: 2.00, 30: 2.50}


@dataclass(frozen=True)
class Expert:
    name: str
    prefix: str
    note: str


EXPERTS = [
    Expert(
        "original",
        "p53_all_a_1000_cached_horizon_adapter_cuda",
        "300-pool tokenizer transferred to 1000-pool cache",
    ),
    Expert(
        "adapted",
        "p53_all_a_1000_adapted_cached_horizon_adapter_cuda",
        "1000-pool domain-adapted tokenizer and long-horizon adapter",
    ),
    Expert(
        "h5_aware_long",
        "p53_all_a_1000_h5_aware_cached_horizon_adapter_cuda",
        "h5-aware tokenizer with original long-horizon adapter weights",
    ),
    Expert(
        "h5_balanced",
        "p53_all_a_1000_h5_aware_cached_horizon_adapter_h5_balanced_cuda",
        "h5-aware tokenizer with h5-balanced adapter weights",
    ),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="P53.13.6 rolling/frozen horizon selector audit.")
    parser.add_argument("--metrics-dir", default=str(PROJECT_ROOT / "results" / "metrics"))
    parser.add_argument("--output-prefix", default="p53_1000_rolling_frozen_horizon_selector")
    parser.add_argument("--tail-dates", type=int, default=120)
    parser.add_argument("--test-chunks", type=int, default=4)
    return parser.parse_args()


def parse_float(value: str) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return float("nan")


def read_summary(path: Path) -> dict[str, dict[int, float]]:
    out: dict[str, dict[int, float]] = {}
    with path.open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            split = row["split"]
            out[split] = {horizon: parse_float(row[f"h{horizon}_rankic_mean"]) for horizon in HORIZONS}
    return out


def read_rankic_by_date(path: Path) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    with path.open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            rows.append(
                {
                    "horizon": int(row["horizon"]),
                    "origin_date": date.fromisoformat(row["origin_date"]),
                    "rankic": parse_float(row["rankic"]),
                    "asset_count": int(float(row["asset_count"])),
                    "split": row["split"],
                }
            )
    return rows


def mean(values: list[float]) -> float:
    clean = [value for value in values if value == value]
    if not clean:
        return float("nan")
    return sum(clean) / len(clean)


def weighted(values: dict[int, float]) -> float:
    total_weight = sum(SCORE_WEIGHTS[horizon] for horizon in values)
    return sum(values[horizon] * SCORE_WEIGHTS[horizon] for horizon in values) / total_weight


def values_for(
    rankic_rows: dict[str, list[dict[str, object]]],
    expert_name: str,
    split: str,
    horizon: int,
    dates: set[date] | None = None,
) -> list[float]:
    values: list[float] = []
    for row in rankic_rows[expert_name]:
        if row["split"] != split or row["horizon"] != horizon:
            continue
        if dates is not None and row["origin_date"] not in dates:
            continue
        values.append(float(row["rankic"]))
    return values


def split_dates(rankic_rows: dict[str, list[dict[str, object]]], split: str) -> list[date]:
    dates: set[date] = set()
    for rows in rankic_rows.values():
        for row in rows:
            if row["split"] == split:
                dates.add(row["origin_date"])
    return sorted(dates)


def tail_set(dates: list[date], count: int) -> set[date]:
    return set(dates[-count:])


def choose_experts(
    rankic_rows: dict[str, list[dict[str, object]]],
    split: str,
    dates: set[date] | None,
) -> dict[int, str]:
    choices: dict[int, str] = {}
    for horizon in HORIZONS:
        scored = []
        for expert in EXPERTS:
            scored.append((mean(values_for(rankic_rows, expert.name, split, horizon, dates)), expert.name))
        scored.sort(key=lambda item: (item[0], item[1]), reverse=True)
        choices[horizon] = scored[0][1]
    return choices


def evaluate_choices(
    rankic_rows: dict[str, list[dict[str, object]]],
    choices: dict[int, str],
    split: str,
    dates: set[date] | None,
) -> dict[int, float]:
    return {
        horizon: mean(values_for(rankic_rows, choices[horizon], split, horizon, dates))
        for horizon in HORIZONS
    }


def make_chunks(dates: list[date], chunk_count: int) -> list[list[date]]:
    if chunk_count <= 0:
        return [dates]
    chunks: list[list[date]] = []
    n = len(dates)
    for index in range(chunk_count):
        start = round(index * n / chunk_count)
        end = round((index + 1) * n / chunk_count)
        if start < end:
            chunks.append(dates[start:end])
    return chunks


def walk_forward_selector(
    rankic_rows: dict[str, list[dict[str, object]]],
    val_tail_choices: dict[int, str],
    test_dates: list[date],
    chunk_count: int,
) -> tuple[dict[int, float], list[dict[str, str]]]:
    chunks = make_chunks(test_dates, chunk_count)
    if not chunks:
        return {horizon: float("nan") for horizon in HORIZONS}, []

    selected_values: dict[int, list[float]] = defaultdict(list)
    selection_rows: list[dict[str, str]] = []
    previous_choices = val_tail_choices
    previous_dates: set[date] | None = None

    for chunk_index, chunk in enumerate(chunks):
        chunk_dates = set(chunk)
        if chunk_index > 0 and previous_dates is not None:
            previous_choices = choose_experts(rankic_rows, "test", previous_dates)
        for horizon in HORIZONS:
            expert_name = previous_choices[horizon]
            selected_values[horizon].extend(values_for(rankic_rows, expert_name, "test", horizon, chunk_dates))
            selection_rows.append(
                {
                    "chunk": str(chunk_index + 1),
                    "start": chunk[0].isoformat(),
                    "end": chunk[-1].isoformat(),
                    "horizon": f"h{horizon}",
                    "expert": expert_name,
                    "source": "val_tail" if chunk_index == 0 else "previous_test_chunk",
                }
            )
        previous_dates = chunk_dates

    return {horizon: mean(selected_values[horizon]) for horizon in HORIZONS}, selection_rows


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    args = parse_args()
    metrics_dir = Path(args.metrics_dir)
    summaries = {
        expert.name: read_summary(metrics_dir / f"{expert.prefix}_summary.csv")
        for expert in EXPERTS
    }
    rankic_rows = {
        expert.name: read_rankic_by_date(metrics_dir / f"{expert.prefix}_rankic_by_date.csv")
        for expert in EXPERTS
    }

    val_dates = split_dates(rankic_rows, "val")
    test_dates = split_dates(rankic_rows, "test")
    val_tail_dates = tail_set(val_dates, args.tail_dates)
    test_tail_dates = tail_set(test_dates, args.tail_dates)

    val_choices = choose_experts(rankic_rows, "val", None)
    val_tail_choices = choose_experts(rankic_rows, "val", val_tail_dates)
    oracle_choices = choose_experts(rankic_rows, "test", None)

    selector_rows: list[dict[str, object]] = []
    report_rows: list[tuple[str, dict[int, float], dict[int, str] | None]] = []

    for expert in EXPERTS:
        test_values = summaries[expert.name]["test"]
        report_rows.append((expert.name, test_values, None))

    report_rows.extend(
        [
            ("validation_mean_selector", evaluate_choices(rankic_rows, val_choices, "test", None), val_choices),
            ("validation_tail_selector", evaluate_choices(rankic_rows, val_tail_choices, "test", None), val_tail_choices),
            (
                "validation_tail_frozen120",
                evaluate_choices(rankic_rows, val_tail_choices, "test", test_tail_dates),
                val_tail_choices,
            ),
            ("test_oracle_upper_bound", evaluate_choices(rankic_rows, oracle_choices, "test", None), oracle_choices),
        ]
    )

    walk_forward_values, walk_forward_rows = walk_forward_selector(
        rankic_rows, val_tail_choices, test_dates, args.test_chunks
    )
    report_rows.insert(-1, ("test_walk_forward_selector", walk_forward_values, None))

    for name, values, choices in report_rows:
        row: dict[str, object] = {
            "branch": name,
            "h1": values[1],
            "h5": values[5],
            "h20": values[20],
            "h30": values[30],
            "weighted": weighted(values),
            "choices": "" if choices is None else ", ".join(f"h{h}={choices[h]}" for h in HORIZONS),
        }
        selector_rows.append(row)

    output_csv = metrics_dir / f"{args.output_prefix}_summary.csv"
    write_csv(output_csv, selector_rows)
    write_csv(metrics_dir / f"{args.output_prefix}_walk_forward_choices.csv", walk_forward_rows)

    lines = [
        "# P53.13.6 Rolling/Frozen Horizon Selector Audit",
        "",
        "This audit compares four 1000-pool token-adapter experts and separates deployable validation/rolling selectors from a non-deployable test-oracle upper bound.",
        "",
        "## Experts",
        "",
        "| expert | description |",
        "|---|---|",
    ]
    for expert in EXPERTS:
        lines.append(f"| {expert.name} | {expert.note} |")

    lines.extend(
        [
            "",
            "## Test Results",
            "",
            "| branch | h1 | h5 | h20 | h30 | weighted | choices |",
            "|---|---:|---:|---:|---:|---:|---|",
        ]
    )
    for row in selector_rows:
        lines.append(
            "| {branch} | {h1:.6f} | {h5:.6f} | {h20:.6f} | {h30:.6f} | {weighted:.6f} | {choices} |".format(
                **row
            )
        )

    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "- The h5-aware tokenizer is useful at the tokenizer-probe level, but both downstream h5-aware adapters underperform the original/adapted 1000-pool adapters.",
            "- Validation-mean and validation-tail selectors are valid deployable selectors because they do not look at test labels.",
            "- The walk-forward selector uses only prior test chunks to select the next chunk, so it is a deployment-style rolling audit rather than a full-test oracle.",
            "- The test-oracle upper bound is included only to show remaining headroom; it must not be reported as a real model.",
            "",
        ]
    )
    output_report = metrics_dir / f"{args.output_prefix}_report.md"
    output_report.write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {output_csv}")
    print(f"wrote {output_report}")


if __name__ == "__main__":
    main()
