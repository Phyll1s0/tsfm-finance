from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="P53.12.3 date-slice audit for cached horizon adapter.")
    parser.add_argument("--metrics-dir", default=str(PROJECT_ROOT / "results" / "metrics"))
    parser.add_argument("--prefix-stem", default="p53_all_a_300_cached_horizon_adapter_cuda_multiseed")
    parser.add_argument("--output-prefix", default="p53_all_a_300_cached_horizon_adapter_cuda_multiseed_date_slices")
    parser.add_argument("--seeds", type=int, nargs="+", default=[7, 42, 2026])
    parser.add_argument("--frozen-tail-dates", type=int, default=120)
    return parser.parse_args()


def fmt(value: float) -> str:
    if pd.isna(value):
        return "nan"
    return f"{float(value):.6f}"


def load_rankic(metrics_dir: Path, prefix_stem: str, seeds: list[int]) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    missing: list[str] = []
    for seed in seeds:
        path = metrics_dir / f"{prefix_stem}_seed{seed}_rankic_by_date.csv"
        if not path.exists():
            missing.append(str(path))
            continue
        frame = pd.read_csv(path)
        frame.insert(0, "seed", seed)
        frame["origin_date"] = pd.to_datetime(frame["origin_date"], errors="coerce")
        frames.append(frame)
    if not frames:
        raise FileNotFoundError("no rankic_by_date files found")
    if missing:
        print("missing rankic files:")
        for path in missing:
            print(f"  {path}")
    return pd.concat(frames, ignore_index=True)


def split_date_slices(frame: pd.DataFrame, frozen_tail_dates: int) -> list[tuple[str, str, set[pd.Timestamp]]]:
    slices: list[tuple[str, str, set[pd.Timestamp]]] = []
    for split, split_frame in frame.groupby("split", sort=True):
        dates = sorted(split_frame["origin_date"].dropna().unique())
        if not dates:
            continue
        slices.append((split, "all", set(dates)))
        tail = dates[-min(frozen_tail_dates, len(dates)) :]
        slices.append((split, f"frozen_tail_{len(tail)}", set(tail)))
        for idx, part in enumerate(np.array_split(np.array(dates, dtype="datetime64[ns]"), 3), start=1):
            if len(part) == 0:
                continue
            label = {1: "early_third", 2: "middle_third", 3: "late_third"}[idx]
            slices.append((split, label, set(pd.to_datetime(part).to_pydatetime())))
        for year, year_frame in split_frame.groupby(split_frame["origin_date"].dt.year, sort=True):
            if pd.isna(year):
                continue
            slices.append((split, f"year_{int(year)}", set(year_frame["origin_date"].dropna().unique())))
    return slices


def summarize_by_seed(frame: pd.DataFrame, frozen_tail_dates: int) -> pd.DataFrame:
    slices = split_date_slices(frame, frozen_tail_dates)
    rows: list[dict[str, object]] = []
    for split, slice_name, dates in slices:
        sliced = frame[(frame["split"] == split) & (frame["origin_date"].isin(dates))]
        if sliced.empty:
            continue
        for (seed, horizon), group in sliced.groupby(["seed", "horizon"], sort=True):
            values = group["rankic"].dropna()
            weights = group["asset_count"].clip(lower=1) if "asset_count" in group else pd.Series(1, index=group.index)
            if values.empty:
                continue
            weighted_mean = float(np.average(group.loc[values.index, "rankic"], weights=weights.loc[values.index]))
            rows.append(
                {
                    "seed": int(seed),
                    "split": split,
                    "slice": slice_name,
                    "horizon": int(horizon),
                    "date_count": int(values.shape[0]),
                    "rankic_mean": float(values.mean()),
                    "rankic_std": float(values.std(ddof=0)),
                    "rankic_min": float(values.min()),
                    "rankic_max": float(values.max()),
                    "rankic_positive_rate": float((values > 0).mean()),
                    "asset_weighted_rankic_mean": weighted_mean,
                }
            )
    return pd.DataFrame(rows)


def summarize_across_seeds(by_seed: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for (split, slice_name, horizon), group in by_seed.groupby(["split", "slice", "horizon"], sort=True):
        seed_count = int(group["seed"].nunique())
        positive_seed_count = int((group["rankic_mean"] > 0).sum())
        rows.append(
            {
                "split": split,
                "slice": slice_name,
                "horizon": int(horizon),
                "seed_count": seed_count,
                "positive_seed_count": positive_seed_count,
                "rankic_mean_mean": float(group["rankic_mean"].mean()),
                "rankic_mean_std": float(group["rankic_mean"].std(ddof=0)),
                "rankic_mean_min": float(group["rankic_mean"].min()),
                "rankic_mean_max": float(group["rankic_mean"].max()),
                "positive_rate_mean": float(group["rankic_positive_rate"].mean()),
                "date_count_min": int(group["date_count"].min()),
                "date_count_max": int(group["date_count"].max()),
                "asset_weighted_rankic_mean": float(group["asset_weighted_rankic_mean"].mean()),
            }
        )
    return pd.DataFrame(rows)


def table_for_slice(aggregate: pd.DataFrame, split: str, slice_name: str) -> list[str]:
    frame = aggregate[(aggregate["split"] == split) & (aggregate["slice"] == slice_name)].sort_values("horizon")
    lines = [
        f"### {split} / {slice_name}",
        "",
        "| horizon | seed+ | mean | std | min | max | pos-date rate | dates |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    if frame.empty:
        lines.append("| n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a |")
        return lines
    for row in frame.to_dict("records"):
        lines.append(
            "| h{horizon} | {positive_seed_count}/{seed_count} | {mean} | {std} | {minv} | {maxv} | {posrate} | {dates} |".format(
                horizon=int(row["horizon"]),
                positive_seed_count=int(row["positive_seed_count"]),
                seed_count=int(row["seed_count"]),
                mean=fmt(row["rankic_mean_mean"]),
                std=fmt(row["rankic_mean_std"]),
                minv=fmt(row["rankic_mean_min"]),
                maxv=fmt(row["rankic_mean_max"]),
                posrate=fmt(row["positive_rate_mean"]),
                dates=f"{int(row['date_count_min'])}-{int(row['date_count_max'])}",
            )
        )
    return lines


def write_report(path: Path, aggregate: pd.DataFrame, frozen_tail_dates: int) -> None:
    lines = [
        "# P53.12.3 Date-Slice and Frozen-Tail Audit",
        "",
        "This report checks whether the P53 cached horizon adapter signal is concentrated in a small part of the test period.",
        "",
        f"- frozen_tail_dates: {frozen_tail_dates}",
        "- seed stability is evaluated by `positive_seed_count / seed_count` for each horizon and slice.",
        "",
    ]
    lines.extend(table_for_slice(aggregate, "test", "all"))
    lines.append("")
    frozen_names = [name for name in aggregate["slice"].unique().tolist() if str(name).startswith("frozen_tail_")]
    for name in sorted(frozen_names):
        lines.extend(table_for_slice(aggregate, "test", str(name)))
        lines.append("")
    for name in ["early_third", "middle_third", "late_third"]:
        lines.extend(table_for_slice(aggregate, "test", name))
        lines.append("")

    year_rows = aggregate[(aggregate["split"] == "test") & (aggregate["slice"].str.startswith("year_"))].copy()
    if not year_rows.empty:
        lines.extend(
            [
                "## Test Year Slices",
                "",
                "| year | horizon | seed+ | mean | std | min | max |",
                "|---|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for row in year_rows.sort_values(["slice", "horizon"]).to_dict("records"):
            lines.append(
                "| {year} | h{horizon} | {positive_seed_count}/{seed_count} | {mean} | {std} | {minv} | {maxv} |".format(
                    year=str(row["slice"]).replace("year_", ""),
                    horizon=int(row["horizon"]),
                    positive_seed_count=int(row["positive_seed_count"]),
                    seed_count=int(row["seed_count"]),
                    mean=fmt(row["rankic_mean_mean"]),
                    std=fmt(row["rankic_mean_std"]),
                    minv=fmt(row["rankic_mean_min"]),
                    maxv=fmt(row["rankic_mean_max"]),
                )
            )
        lines.append("")

    lines.extend(
        [
            "Interpretation:",
            "- Strong result: h5/h20/h30 remain positive in all seeds for all-test and frozen-tail slices.",
            "- Warning sign: a horizon has low positive-seed count, high std, or flips negative in late/frozen slices.",
            "- This audit is still a ranking metric audit; it does not include transaction cost or turnover.",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    metrics_dir = Path(args.metrics_dir)
    frame = load_rankic(metrics_dir, args.prefix_stem, args.seeds)
    by_seed = summarize_by_seed(frame, args.frozen_tail_dates)
    aggregate = summarize_across_seeds(by_seed)
    by_seed_path = metrics_dir / f"{args.output_prefix}_by_seed.csv"
    aggregate_path = metrics_dir / f"{args.output_prefix}_aggregate.csv"
    report_path = metrics_dir / f"{args.output_prefix}_report.md"
    by_seed.to_csv(by_seed_path, index=False)
    aggregate.to_csv(aggregate_path, index=False)
    write_report(report_path, aggregate, args.frozen_tail_dates)
    print(f"wrote {by_seed_path}")
    print(f"wrote {aggregate_path}")
    print(f"wrote {report_path}")


if __name__ == "__main__":
    main()
