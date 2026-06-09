from __future__ import annotations

import csv
from pathlib import Path
from statistics import mean, pstdev


ROOT = Path(__file__).resolve().parents[1]
METRICS = ROOT / "results" / "metrics"

RUNS = [
    ("7", "p51_all_a_300_no_ce_cuda_ablation_summary.csv"),
    ("42", "p51_all_a_300_no_ce_seed42_cuda_summary.csv"),
    ("2026", "p51_all_a_300_no_ce_seed2026_cuda_summary.csv"),
]


def read_rows(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def fmt(value: float) -> str:
    if value != value:
        return "NA"
    return f"{value:.6f}"


def build() -> None:
    rows: list[dict[str, str]] = []
    for seed, filename in RUNS:
        data = [row for row in read_rows(METRICS / filename) if row.get("split") == "test"]
        by_horizon = {int(row["horizon"]): float(row["mean_rankic"]) for row in data}
        macro = sum(by_horizon.values()) / len(by_horizon) if by_horizon else float("nan")
        rows.append(
            {
                "seed": seed,
                "h5_rankic": fmt(by_horizon.get(5, float("nan"))),
                "h20_rankic": fmt(by_horizon.get(20, float("nan"))),
                "h30_rankic": fmt(by_horizon.get(30, float("nan"))),
                "macro_rankic": fmt(macro),
            }
        )

    aggregate_rows: list[dict[str, str]] = []
    for key in ["h5_rankic", "h20_rankic", "h30_rankic", "macro_rankic"]:
        values = [float(row[key]) for row in rows if row[key] != "NA"]
        aggregate_rows.append(
            {
                "metric": key,
                "mean": fmt(mean(values)) if values else "NA",
                "std": fmt(pstdev(values)) if len(values) > 1 else "NA",
                "min": fmt(min(values)) if values else "NA",
                "max": fmt(max(values)) if values else "NA",
                "count": str(len(values)),
            }
        )

    output_csv = METRICS / "p51_no_ce_seed_stability.csv"
    output_md = METRICS / "p51_no_ce_seed_stability_report.md"
    with output_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    lines = [
        "# P51 no-CE Seed Stability",
        "",
        "All runs use all-A 300 cached features, patch5/stride5, rank_weight=0.03, ce_weight=0.",
        "",
        "| seed | h5 | h20 | h30 | macro |",
        "|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            "| {seed} | {h5_rankic} | {h20_rankic} | {h30_rankic} | {macro_rankic} |".format(**row)
        )
    lines.extend(["", "## Aggregate", "", "| metric | mean | std | min | max | count |", "|---|---:|---:|---:|---:|---:|"])
    for row in aggregate_rows:
        lines.append("| {metric} | {mean} | {std} | {min} | {max} | {count} |".format(**row))
    lines.extend(
        [
            "",
            "Interpretation:",
            "- The seed-7 no-CE run is strong, but seed 42 and seed 2026 are much weaker.",
            "- Therefore no-CE should be treated as a promising but unstable variant, not yet a final model.",
            "- Future deployment should use multi-seed rank ensembles or stronger validation before claiming improvement.",
            "",
        ]
    )
    output_md.write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {output_csv}")
    print(f"wrote {output_md}")


if __name__ == "__main__":
    build()
