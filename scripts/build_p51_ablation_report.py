from __future__ import annotations

import csv
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
METRICS = ROOT / "results" / "metrics"

RUNS = [
    ("baseline_patch5_ce_rank", "p51_all_a_300_patch_transformer_cuda_pilot_summary.csv"),
    ("no_ce", "p51_all_a_300_no_ce_cuda_ablation_summary.csv"),
    ("no_rank", "p51_all_a_300_no_rank_cuda_ablation_summary.csv"),
    ("patch10_stride5", "p51_all_a_300_patch10_stride5_cuda_ablation_summary.csv"),
    ("h20_single_no_ce", "p51_all_a_300_h20_single_no_ce_cuda_ablation_summary.csv"),
    ("h30_single_no_ce", "p51_all_a_300_h30_single_no_ce_cuda_ablation_summary.csv"),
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
    for label, filename in RUNS:
        data = [row for row in read_rows(METRICS / filename) if row.get("split") == "test"]
        by_horizon = {int(row["horizon"]): float(row["mean_rankic"]) for row in data}
        if by_horizon:
            macro = sum(by_horizon.values()) / len(by_horizon)
        else:
            macro = float("nan")
        rows.append(
            {
                "variant": label,
                "h5_rankic": fmt(by_horizon.get(5, float("nan"))),
                "h20_rankic": fmt(by_horizon.get(20, float("nan"))),
                "h30_rankic": fmt(by_horizon.get(30, float("nan"))),
                "macro_rankic": fmt(macro),
                "status": "complete" if by_horizon else "missing",
            }
        )

    baseline = next((row for row in rows if row["variant"] == "baseline_patch5_ce_rank"), None)
    baseline_macro = float(baseline["macro_rankic"]) if baseline and baseline["macro_rankic"] != "NA" else float("nan")
    for row in rows:
        macro = float(row["macro_rankic"]) if row["macro_rankic"] != "NA" else float("nan")
        row["lift_vs_baseline_macro"] = fmt(macro - baseline_macro)

    output_csv = METRICS / "p51_ablation_comparison.csv"
    output_md = METRICS / "p51_ablation_report.md"
    with output_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    lines = [
        "# P51 Ablation Report",
        "",
        "All rows use all-A 300 cached features, context=60, d_model=64, 2-layer Patch Transformer, seed=7.",
        "",
        "| variant | h5 | h20 | h30 | macro | lift vs baseline | status |",
        "|---|---:|---:|---:|---:|---:|---|",
    ]
    for row in rows:
        lines.append(
            "| {variant} | {h5_rankic} | {h20_rankic} | {h30_rankic} | {macro_rankic} | {lift_vs_baseline_macro} | {status} |".format(
                **row
            )
        )
    lines.extend(
        [
            "",
            "Current interpretation:",
            "- `no_ce` is the strongest completed variant, so the Chronos-style return-bin CE head is not yet helping this RankIC task.",
            "- `no_rank` is weaker than the baseline, so cross-sectional rank loss is useful.",
            "- `patch10_stride5` is weaker than patch5, suggesting overly coarse patches lose useful K-line detail.",
            "- Completed single-horizon h20/h30 variants do not beat the multi-horizon no-CE model.",
            "",
        ]
    )
    output_md.write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {output_csv}")
    print(f"wrote {output_md}")


if __name__ == "__main__":
    build()
