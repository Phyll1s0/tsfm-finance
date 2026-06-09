from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def parse_run_arg(raw: str) -> Path:
    return resolve_path(Path(raw))


def resolve_path(path: Path) -> Path:
    if path.is_absolute():
        return path
    return PROJECT_ROOT / path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare Monash window metrics on common valid windows.")
    parser.add_argument("--window-metrics", action="append", type=parse_run_arg, required=True)
    parser.add_argument("--models", nargs="+", required=True)
    parser.add_argument(
        "--key-columns",
        nargs="+",
        default=["series_id", "window_id", "target_start", "target_end"],
    )
    parser.add_argument("--output-prefix", required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    frames = []
    for path in args.window_metrics:
        frame = pd.read_csv(path)
        frame["source_file"] = str(path)
        frames.append(frame)
    data = pd.concat(frames, ignore_index=True)
    data = data[data["model"].isin(args.models)].copy()
    for column in ["mae", "rmse", "mase", "scaled_mae_vs_random_walk"]:
        if column in data:
            data[column] = pd.to_numeric(data[column], errors="coerce")

    required = set(args.key_columns + ["model", "mae", "scaled_mae_vs_random_walk"])
    missing = required - set(data.columns)
    if missing:
        raise SystemExit(f"Missing required columns: {sorted(missing)}")

    valid = data.dropna(subset=["mae", "scaled_mae_vs_random_walk"]).copy()
    valid = valid.drop_duplicates(subset=args.key_columns + ["model"], keep="first")
    key_model_counts = valid.groupby(args.key_columns)["model"].nunique()
    common_keys = key_model_counts[key_model_counts == len(args.models)].reset_index()[args.key_columns]
    aligned = valid.merge(common_keys, on=args.key_columns, how="inner")

    summary = (
        aligned.groupby("model", as_index=False)
        .agg(
            mean_mae=("mae", "mean"),
            mean_rmse=("rmse", "mean"),
            mean_mase=("mase", "mean"),
            mean_scaled_mae_vs_random_walk=("scaled_mae_vs_random_walk", "mean"),
            median_scaled_mae_vs_random_walk=("scaled_mae_vs_random_walk", "median"),
            window_count=("mae", "count"),
        )
        .sort_values("mean_scaled_mae_vs_random_walk")
    )
    summary["improvement_vs_random_walk_pct"] = (
        1.0 - summary["mean_scaled_mae_vs_random_walk"].astype(float)
    ) * 100.0
    if "random_walk" in set(summary["model"]):
        random_walk_mae = float(summary.loc[summary["model"] == "random_walk", "mean_mae"].iloc[0])
        summary["mae_improvement_vs_random_walk_pct"] = (
            1.0 - summary["mean_mae"].astype(float) / random_walk_mae
        ) * 100.0
    else:
        summary["mae_improvement_vs_random_walk_pct"] = np.nan

    output_prefix = resolve_path(Path(args.output_prefix))
    output_prefix.parent.mkdir(parents=True, exist_ok=True)
    aligned_path = output_prefix.with_name(f"{output_prefix.name}_aligned_rows.csv")
    summary_path = output_prefix.with_name(f"{output_prefix.name}_summary.csv")
    aligned.to_csv(aligned_path, index=False)
    summary.to_csv(summary_path, index=False)

    print(summary.to_string(index=False))
    print(f"Common valid windows: {len(common_keys)}")
    print(f"Saved aligned rows: {aligned_path}")
    print(f"Saved summary: {summary_path}")


if __name__ == "__main__":
    main()
