from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
METRICS = PROJECT_ROOT / "results" / "metrics"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="P60.2c PatchTST multi-seed/frozen-tail robustness audit.")
    parser.add_argument("--metrics-dir", default=str(METRICS))
    parser.add_argument(
        "--prefix-stem",
        default="p60_patchtst_tiny_robust_all_a_300_h5_h20_h30_ctx60_p15s15_dm16_l1",
    )
    parser.add_argument("--output-prefix", default="p60_patchtst_tiny_robustness_audit")
    parser.add_argument("--seeds", type=int, nargs="+", default=[7, 42, 2026])
    parser.add_argument("--frozen-tail-dates", type=int, default=120)
    return parser.parse_args()


def fmt(value: float) -> str:
    if pd.isna(value):
        return "nan"
    return f"{float(value):.6f}"


def load_seed_rankic(metrics_dir: Path, prefix_stem: str, seeds: list[int]) -> pd.DataFrame:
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
        frame["horizon"] = frame["horizon"].astype(int)
        frame["rankic"] = pd.to_numeric(frame["rankic"], errors="coerce")
        frames.append(frame)
    if not frames:
        raise FileNotFoundError("no PatchTST seed rankic files found")
    if missing:
        print("missing rankic files:")
        for path in missing:
            print(f"  {path}")
    return pd.concat(frames, ignore_index=True)


def load_seed_directions(metrics_dir: Path, prefix_stem: str, seeds: list[int]) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    missing: list[str] = []
    usecols = ["split", "symbol", "origin_date", "horizon", "true_return", "pred_score"]
    for seed in seeds:
        path = metrics_dir / f"{prefix_stem}_seed{seed}_directions.csv"
        if not path.exists():
            missing.append(str(path))
            continue
        frame = pd.read_csv(path, usecols=usecols)
        frame.insert(0, "seed", seed)
        frame["origin_date"] = pd.to_datetime(frame["origin_date"], errors="coerce")
        frame["horizon"] = frame["horizon"].astype(int)
        frames.append(frame)
    if missing:
        print("missing direction files:")
        for path in missing:
            print(f"  {path}")
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def rankic_by_date(frame: pd.DataFrame, score_col: str) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for (split, horizon, origin_date), group in frame.groupby(["split", "horizon", "origin_date"], sort=True):
        valid = group[["true_return", score_col]].replace([np.inf, -np.inf], np.nan).dropna()
        if len(valid) < 2 or valid["true_return"].nunique() < 2 or valid[score_col].nunique() < 2:
            continue
        score = valid["true_return"].rank(method="average").corr(
            valid[score_col].rank(method="average"),
            method="pearson",
        )
        if pd.notna(score):
            rows.append(
                {
                    "split": split,
                    "horizon": int(horizon),
                    "origin_date": pd.Timestamp(origin_date).date().isoformat(),
                    "rankic": float(score),
                    "asset_count": int(len(valid)),
                }
            )
    return pd.DataFrame(rows)


def build_rank_mean_ensemble(directions: pd.DataFrame) -> pd.DataFrame:
    if directions.empty:
        return pd.DataFrame()
    keys = ["split", "origin_date", "horizon", "seed"]
    ranked = directions.copy()
    ranked["pred_rank_pct"] = ranked.groupby(keys)["pred_score"].rank(method="average", pct=True)
    ensemble = (
        ranked.groupby(["split", "symbol", "origin_date", "horizon"], as_index=False)
        .agg(
            true_return=("true_return", "mean"),
            pred_rank_mean=("pred_rank_pct", "mean"),
            seed_count=("seed", "nunique"),
        )
    )
    return rankic_by_date(ensemble, "pred_rank_mean")


def split_date_slices(frame: pd.DataFrame, frozen_tail_dates: int) -> list[tuple[str, str, set[pd.Timestamp]]]:
    slices: list[tuple[str, str, set[pd.Timestamp]]] = []
    for split, split_frame in frame.groupby("split", sort=True):
        dates = sorted(split_frame["origin_date"].dropna().unique())
        if not dates:
            continue
        slices.append((str(split), "all", set(dates)))
        tail = dates[-min(frozen_tail_dates, len(dates)) :]
        slices.append((str(split), f"frozen_tail_{len(tail)}", set(tail)))
        for idx, part in enumerate(np.array_split(np.array(dates, dtype="datetime64[ns]"), 3), start=1):
            if len(part) == 0:
                continue
            label = {1: "early_third", 2: "middle_third", 3: "late_third"}[idx]
            slices.append((str(split), label, set(pd.to_datetime(part).to_pydatetime())))
        for year, year_frame in split_frame.groupby(split_frame["origin_date"].dt.year, sort=True):
            if pd.isna(year):
                continue
            slices.append((str(split), f"year_{int(year)}", set(year_frame["origin_date"].dropna().unique())))
    return slices


def summarize_by_seed(frame: pd.DataFrame, frozen_tail_dates: int) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for split, slice_name, dates in split_date_slices(frame, frozen_tail_dates):
        sliced = frame[(frame["split"].astype(str) == split) & frame["origin_date"].isin(dates)]
        if sliced.empty:
            continue
        for (seed, horizon), group in sliced.groupby(["seed", "horizon"], sort=True):
            values = group["rankic"].dropna()
            if values.empty:
                continue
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
                }
            )
    return pd.DataFrame(rows)


def summarize_across_seeds(by_seed: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for (split, slice_name, horizon), group in by_seed.groupby(["split", "slice", "horizon"], sort=True):
        rows.append(
            {
                "split": split,
                "slice": slice_name,
                "horizon": int(horizon),
                "seed_count": int(group["seed"].nunique()),
                "positive_seed_count": int((group["rankic_mean"] > 0).sum()),
                "rankic_mean_mean": float(group["rankic_mean"].mean()),
                "rankic_mean_std": float(group["rankic_mean"].std(ddof=0)),
                "rankic_mean_min": float(group["rankic_mean"].min()),
                "rankic_mean_max": float(group["rankic_mean"].max()),
                "positive_rate_mean": float(group["rankic_positive_rate"].mean()),
                "date_count_min": int(group["date_count"].min()),
                "date_count_max": int(group["date_count"].max()),
            }
        )
    return pd.DataFrame(rows)


def summarize_ensemble(rankic: pd.DataFrame) -> pd.DataFrame:
    if rankic.empty:
        return pd.DataFrame()
    return (
        rankic.groupby(["split", "horizon"], as_index=False)
        .agg(
            mean_rankic=("rankic", "mean"),
            std_rankic=("rankic", "std"),
            date_count=("rankic", "count"),
            positive_rate=("rankic", lambda values: float((values > 0).mean())),
        )
        .sort_values(["split", "horizon"])
    )


def table_for_slice(aggregate: pd.DataFrame, split: str, slice_name: str) -> list[str]:
    frame = aggregate[(aggregate["split"].astype(str) == split) & (aggregate["slice"].astype(str) == slice_name)]
    frame = frame.sort_values("horizon")
    lines = [
        f"### {split} / {slice_name}",
        "",
        "| horizon | seed+ | seed mean | seed std | min | max | pos-date rate | dates |",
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


def markdown_table(frame: pd.DataFrame, columns: list[str]) -> list[str]:
    if frame.empty:
        return ["| n/a |", "|---|", "| n/a |"]
    header = "| " + " | ".join(columns) + " |"
    sep = "| " + " | ".join("---" for _ in columns) + " |"
    lines = [header, sep]
    for row in frame[columns].to_dict("records"):
        values: list[str] = []
        for col in columns:
            value = row[col]
            if isinstance(value, (float, np.floating)):
                values.append(fmt(float(value)))
            else:
                values.append(str(value))
        lines.append("| " + " | ".join(values) + " |")
    return lines


def write_report(path: Path, aggregate: pd.DataFrame, ensemble_summary: pd.DataFrame, frozen_tail_dates: int) -> None:
    lines = [
        "# P60.2c PatchTST Robustness Audit",
        "",
        "This report checks whether the tiny PatchTST result is stable across random seeds and late/frozen test windows.",
        "",
        f"- frozen_tail_dates: {frozen_tail_dates}",
        "- `seed+` means how many seeds have positive mean RankIC for that slice.",
        "- `rank_mean_ensemble` averages each seed's within-date predicted rank, then recomputes RankIC.",
        "",
    ]
    lines.extend(table_for_slice(aggregate, "test", "all"))
    lines.append("")
    frozen_names = [name for name in aggregate["slice"].dropna().unique().tolist() if str(name).startswith("frozen_tail_")]
    for name in sorted(frozen_names):
        lines.extend(table_for_slice(aggregate, "test", str(name)))
        lines.append("")
    for name in ["early_third", "middle_third", "late_third"]:
        lines.extend(table_for_slice(aggregate, "test", name))
        lines.append("")
    if not ensemble_summary.empty:
        lines.extend(
            [
                "## Rank-Mean Ensemble",
                "",
                *markdown_table(
                    ensemble_summary[ensemble_summary["split"].astype(str) == "test"].sort_values("horizon"),
                    ["split", "horizon", "mean_rankic", "std_rankic", "date_count", "positive_rate"],
                ),
                "",
            ]
        )
    lines.extend(
        [
            "Interpretation:",
            "- Strong result: all horizons keep positive RankIC across all seeds and the frozen tail.",
            "- Warning sign: single-seed mean is high but seed std is large, or a late/frozen slice flips negative.",
            "- This is still a ranking benchmark; transaction cost and live-label validation remain separate audits.",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    metrics_dir = Path(args.metrics_dir)
    metrics_dir.mkdir(parents=True, exist_ok=True)

    rankic = load_seed_rankic(metrics_dir, args.prefix_stem, args.seeds)
    by_seed = summarize_by_seed(rankic, args.frozen_tail_dates)
    aggregate = summarize_across_seeds(by_seed)

    directions = load_seed_directions(metrics_dir, args.prefix_stem, args.seeds)
    ensemble_rankic = build_rank_mean_ensemble(directions)
    ensemble_summary = summarize_ensemble(ensemble_rankic)

    by_seed_path = metrics_dir / f"{args.output_prefix}_by_seed.csv"
    aggregate_path = metrics_dir / f"{args.output_prefix}_aggregate.csv"
    ensemble_rankic_path = metrics_dir / f"{args.output_prefix}_rank_mean_ensemble_rankic_by_date.csv"
    ensemble_summary_path = metrics_dir / f"{args.output_prefix}_rank_mean_ensemble_summary.csv"
    report_path = metrics_dir / f"{args.output_prefix}_report.md"

    by_seed.to_csv(by_seed_path, index=False)
    aggregate.to_csv(aggregate_path, index=False)
    ensemble_rankic.to_csv(ensemble_rankic_path, index=False)
    ensemble_summary.to_csv(ensemble_summary_path, index=False)
    write_report(report_path, aggregate, ensemble_summary, args.frozen_tail_dates)

    print(f"wrote {by_seed_path}")
    print(f"wrote {aggregate_path}")
    print(f"wrote {ensemble_rankic_path}")
    print(f"wrote {ensemble_summary_path}")
    print(f"wrote {report_path}")


if __name__ == "__main__":
    main()
