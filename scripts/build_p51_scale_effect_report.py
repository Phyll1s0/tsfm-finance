from __future__ import annotations

import csv
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
METRICS = ROOT / "results" / "metrics"


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def as_float(row: dict[str, str], key: str) -> float:
    value = row.get(key, "")
    if value == "":
        return float("nan")
    return float(value)


def fmt(value: float) -> str:
    if value != value:
        return "NA"
    return f"{value:.6f}"


def transformer_rows(sample: int) -> dict[int, dict[str, str]]:
    path = METRICS / f"p51_all_a_{sample}_patch_transformer_cuda_pilot_summary.csv"
    rows = read_csv(path)
    out: dict[int, dict[str, str]] = {}
    for row in rows:
        if row.get("split") == "test":
            out[int(row["horizon"])] = row
    return out


def ridge_rows(sample: int) -> dict[int, dict[str, str]]:
    path = METRICS / f"p51_compare_ridge_all_a_{sample}_seed7_summary.csv"
    rows = read_csv(path)
    out: dict[int, dict[str, str]] = {}
    for row in rows:
        if row.get("score") == "kline_ridge":
            out[int(row["horizon"])] = row
    return out


def build() -> None:
    comparison_rows: list[dict[str, str]] = []
    for sample in [300, 1000, 3000]:
        p51 = transformer_rows(sample)
        ridge = ridge_rows(sample)
        horizons = sorted(set(p51) | set(ridge))
        for horizon in horizons:
            p51_rankic = as_float(p51.get(horizon, {}), "mean_rankic")
            ridge_rankic = as_float(ridge.get(horizon, {}), "test_rankic_mean")
            comparison_rows.append(
                {
                    "sample": str(sample),
                    "horizon": str(horizon),
                    "p51_rankic": fmt(p51_rankic),
                    "ridge_rankic": fmt(ridge_rankic),
                    "lift": fmt(p51_rankic - ridge_rankic),
                    "p51_dates": p51.get(horizon, {}).get("rankic_date_count", ""),
                    "ridge_dates": ridge.get(horizon, {}).get("test_dates", ""),
                    "status": "complete" if p51.get(horizon) and ridge.get(horizon) else "partial",
                }
            )

    output_csv = METRICS / "p51_scale_effect_comparison.csv"
    output_md = METRICS / "p51_scale_effect_report.md"
    if comparison_rows:
        with output_csv.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(comparison_rows[0]))
            writer.writeheader()
            writer.writerows(comparison_rows)

    complete_rows = [row for row in comparison_rows if row["status"] == "complete"]
    lines = [
        "# P51 Scale Effect Comparison",
        "",
        "This report compares the P51 Financial Patch Transformer against the same-seed Ridge baseline.",
        "",
        "| sample | horizon | P51 RankIC | Ridge RankIC | lift | P51 dates | Ridge dates | status |",
        "|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for row in comparison_rows:
        lines.append(
            "| {sample} | {horizon} | {p51_rankic} | {ridge_rankic} | {lift} | {p51_dates} | {ridge_dates} | {status} |".format(
                **row
            )
        )
    lines.extend(
        [
            "",
            "Notes:",
            "- P51 is multi-horizon and uses a common valid sample; h5/h20 may have fewer dates than Ridge.",
            "- Treat partial rows as placeholders until both P51 and Ridge outputs exist.",
            "- The next stricter audit should use identical date intersections and rolling/purged windows.",
            "",
        ]
    )
    if complete_rows:
        positive = [row for row in complete_rows if row["lift"] != "NA" and float(row["lift"]) > 0]
        lines.append(f"Complete comparisons: {len(complete_rows)}, positive P51 lifts: {len(positive)}.")
        lines.append("")
    output_md.write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {output_csv}")
    print(f"wrote {output_md}")


if __name__ == "__main__":
    build()
