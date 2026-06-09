from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Summarize P53 cached horizon adapter multi-seed runs.")
    parser.add_argument("--metrics-dir", default=str(PROJECT_ROOT / "results" / "metrics"))
    parser.add_argument("--prefix-stem", default="p53_all_a_300_cached_horizon_adapter_cuda_multiseed")
    parser.add_argument("--output-prefix", default="p53_all_a_300_cached_horizon_adapter_cuda_multiseed")
    parser.add_argument("--seeds", type=int, nargs="+", default=[7, 42, 2026])
    return parser.parse_args()


def fmt(value: float) -> str:
    if pd.isna(value):
        return "nan"
    return f"{float(value):.6f}"


def main() -> None:
    args = parse_args()
    metrics_dir = Path(args.metrics_dir)
    rows: list[pd.DataFrame] = []
    missing: list[int] = []
    for seed in args.seeds:
        summary_path = metrics_dir / f"{args.prefix_stem}_seed{seed}_summary.csv"
        if not summary_path.exists():
            missing.append(seed)
            continue
        frame = pd.read_csv(summary_path)
        frame.insert(0, "seed", seed)
        frame.insert(1, "run", f"{args.prefix_stem}_seed{seed}")
        rows.append(frame)

    output_dir = metrics_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    combined_path = output_dir / f"{args.output_prefix}_combined_summary.csv"
    aggregate_path = output_dir / f"{args.output_prefix}_aggregate_summary.csv"
    report_path = output_dir / f"{args.output_prefix}_report.md"

    if not rows:
        report_path.write_text(
            "# P53.12 Cached Horizon Adapter Multi-Seed Report\n\nNo seed summary files found.\n",
            encoding="utf-8",
        )
        raise SystemExit(f"no completed seed summary files found under {metrics_dir}")

    combined = pd.concat(rows, ignore_index=True)
    combined.to_csv(combined_path, index=False)

    metric_cols = [
        column
        for column in combined.columns
        if column.endswith("_rankic_mean") or column in {"rankic_macro", "rankic_weighted", "direction_accuracy"}
    ]
    aggregate_rows: list[dict[str, object]] = []
    for split, split_frame in combined.groupby("split", sort=True):
        row: dict[str, object] = {
            "split": split,
            "seed_count": int(split_frame["seed"].nunique()),
            "seeds": ",".join(str(seed) for seed in sorted(split_frame["seed"].unique())),
        }
        for column in metric_cols:
            row[f"{column}_mean"] = float(split_frame[column].mean())
            row[f"{column}_std"] = float(split_frame[column].std(ddof=0))
            row[f"{column}_min"] = float(split_frame[column].min())
            row[f"{column}_max"] = float(split_frame[column].max())
        aggregate_rows.append(row)
    aggregate = pd.DataFrame(aggregate_rows)
    aggregate.to_csv(aggregate_path, index=False)

    lines = [
        "# P53.12 Cached Horizon Adapter Multi-Seed Report",
        "",
        "This report checks whether the strong P53.11 cached horizon adapter result is seed-stable.",
        "",
        f"- prefix_stem: `{args.prefix_stem}`",
        f"- completed seeds: {', '.join(map(str, sorted(combined['seed'].unique())))}",
        f"- missing seeds: {', '.join(map(str, missing)) if missing else 'none'}",
        "",
        "## Per-Seed Test Summary",
        "",
        "| seed | h1 | h5 | h20 | h30 | macro | weighted | dir acc |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    test_frame = combined[combined["split"] == "test"].sort_values("seed")
    for row in test_frame.to_dict("records"):
        lines.append(
            "| {seed} | {h1} | {h5} | {h20} | {h30} | {macro} | {weighted} | {direction} |".format(
                seed=int(row["seed"]),
                h1=fmt(row.get("h1_rankic_mean")),
                h5=fmt(row.get("h5_rankic_mean")),
                h20=fmt(row.get("h20_rankic_mean")),
                h30=fmt(row.get("h30_rankic_mean")),
                macro=fmt(row.get("rankic_macro")),
                weighted=fmt(row.get("rankic_weighted")),
                direction=fmt(row.get("direction_accuracy")),
            )
        )

    lines.extend(
        [
            "",
            "## Aggregate Test Summary",
            "",
            "| metric | mean | std | min | max |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    test_aggregate = aggregate[aggregate["split"] == "test"]
    if not test_aggregate.empty:
        row = test_aggregate.iloc[0]
        for metric in ["h1_rankic_mean", "h5_rankic_mean", "h20_rankic_mean", "h30_rankic_mean", "rankic_macro", "rankic_weighted"]:
            lines.append(
                "| {metric} | {mean} | {std} | {minv} | {maxv} |".format(
                    metric=metric,
                    mean=fmt(row.get(f"{metric}_mean")),
                    std=fmt(row.get(f"{metric}_std")),
                    minv=fmt(row.get(f"{metric}_min")),
                    maxv=fmt(row.get(f"{metric}_max")),
                )
            )

    lines.extend(
        [
            "",
            "Interpretation checklist:",
            "- If h5/h20/h30 stay positive across seeds, P53.11 is not a single-seed accident.",
            "- If one horizon has high std or flips negative, that horizon should be treated as exploratory until frozen/date-slice audit.",
            "- This report still does not replace P53.12.3 frozen-tail/date-slice validation.",
            "",
        ]
    )
    report_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {combined_path}")
    print(f"wrote {aggregate_path}")
    print(f"wrote {report_path}")


if __name__ == "__main__":
    main()
