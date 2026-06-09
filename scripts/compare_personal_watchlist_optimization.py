from __future__ import annotations

import argparse
import re
from pathlib import Path

import pandas as pd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare personal watchlist optimization stages.")
    parser.add_argument(
        "--old-ridge",
        default="results/metrics/finlite_ridge_personal_watchlist_multi_horizon_rankic_comparison.csv",
    )
    parser.add_argument(
        "--kline-ridge",
        default="results/metrics/finlite_ridge_personal_watchlist_kline_v2_ablation_comparison.csv",
    )
    parser.add_argument(
        "--tsmixer-pattern",
        default="results/metrics/finlite_tsmixer_personal_watchlist_kline_v2_sweep_*_rankic_summary.csv",
    )
    parser.add_argument(
        "--output",
        default="results/metrics/personal_watchlist_latest_optimization_comparison.csv",
    )
    return parser.parse_args()


def horizon_from_run(run: str) -> int | None:
    match = re.search(r"_h(\d+)_", run)
    return int(match.group(1)) if match else None


def load_tsmixer_best(pattern: str) -> pd.DataFrame:
    rows: list[dict] = []
    for path in sorted(Path().glob(pattern)):
        frame = pd.read_csv(path)
        model_rows = frame[frame["model"].astype(str).str.contains("finlite_tsmixer", na=False)]
        if model_rows.empty:
            continue
        row = model_rows.iloc[0].to_dict()
        run = path.stem.replace("_rankic_summary", "")
        horizon = horizon_from_run(run)
        if horizon is None:
            continue
        rows.append(
            {
                "horizon": horizon,
                "tsmixer_run": run,
                "tsmixer_rank_ic": row["mean_rank_ic"],
                "tsmixer_rank_ic_ir": row["rank_ic_ir"],
                "tsmixer_spread": row["mean_long_short_spread"],
                "tsmixer_da": row["mean_directional_accuracy"],
                "tsmixer_pos_rate": row["positive_rank_ic_rate"],
            }
        )
    if not rows:
        return pd.DataFrame(
            columns=[
                "horizon",
                "tsmixer_run",
                "tsmixer_rank_ic",
                "tsmixer_rank_ic_ir",
                "tsmixer_spread",
                "tsmixer_da",
                "tsmixer_pos_rate",
            ]
        )
    data = pd.DataFrame(rows)
    return (
        data.sort_values(["horizon", "tsmixer_rank_ic"], ascending=[True, False])
        .groupby("horizon", as_index=False)
        .head(1)
    )


def main() -> None:
    args = parse_args()
    old = pd.read_csv(args.old_ridge)
    old = old[
        [
            "horizon",
            "mean_rank_ic",
            "rank_ic_ir",
            "mean_long_short_spread",
            "mean_directional_accuracy",
            "positive_rank_ic_rate",
        ]
    ].rename(
        columns={
            "mean_rank_ic": "old_ridge_rank_ic",
            "rank_ic_ir": "old_ridge_rank_ic_ir",
            "mean_long_short_spread": "old_ridge_spread",
            "mean_directional_accuracy": "old_ridge_da",
            "positive_rank_ic_rate": "old_ridge_pos_rate",
        }
    )

    kline = pd.read_csv(args.kline_ridge)
    kline = kline[
        [
            "horizon",
            "kline_v2_mean_rank_ic",
            "kline_v2_rank_ic_ir",
            "kline_v2_mean_long_short_spread",
            "kline_v2_mean_directional_accuracy",
            "kline_v2_positive_rank_ic_rate",
        ]
    ].rename(
        columns={
            "kline_v2_mean_rank_ic": "kline_ridge_rank_ic",
            "kline_v2_rank_ic_ir": "kline_ridge_rank_ic_ir",
            "kline_v2_mean_long_short_spread": "kline_ridge_spread",
            "kline_v2_mean_directional_accuracy": "kline_ridge_da",
            "kline_v2_positive_rank_ic_rate": "kline_ridge_pos_rate",
        }
    )

    tsmixer = load_tsmixer_best(args.tsmixer_pattern)
    comparison = old.merge(kline, on="horizon", how="left").merge(tsmixer, on="horizon", how="left")
    comparison["kline_vs_old_rank_ic_lift_pct"] = (
        comparison["kline_ridge_rank_ic"] / comparison["old_ridge_rank_ic"] - 1.0
    ) * 100.0
    comparison["tsmixer_vs_old_rank_ic_lift_pct"] = (
        comparison["tsmixer_rank_ic"] / comparison["old_ridge_rank_ic"] - 1.0
    ) * 100.0
    comparison["tsmixer_vs_kline_ridge_lift_pct"] = (
        comparison["tsmixer_rank_ic"] / comparison["kline_ridge_rank_ic"] - 1.0
    ) * 100.0
    comparison["best_current_model"] = "kline_ridge"
    use_tsmixer = comparison["tsmixer_rank_ic"].notna() & (
        comparison["tsmixer_rank_ic"] > comparison["kline_ridge_rank_ic"]
    )
    comparison.loc[use_tsmixer, "best_current_model"] = "tsmixer_kline_v2"
    comparison["best_current_rank_ic"] = comparison[["kline_ridge_rank_ic", "tsmixer_rank_ic"]].max(axis=1)
    comparison["best_vs_old_rank_ic_lift_pct"] = (
        comparison["best_current_rank_ic"] / comparison["old_ridge_rank_ic"] - 1.0
    ) * 100.0

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    comparison.to_csv(output, index=False)

    display_columns = [
        "horizon",
        "old_ridge_rank_ic",
        "kline_ridge_rank_ic",
        "tsmixer_rank_ic",
        "best_current_model",
        "best_current_rank_ic",
        "kline_vs_old_rank_ic_lift_pct",
        "tsmixer_vs_kline_ridge_lift_pct",
        "best_vs_old_rank_ic_lift_pct",
        "kline_ridge_spread",
        "tsmixer_spread",
    ]
    print(comparison[display_columns].to_string(index=False))
    print(f"Saved comparison: {output}")


if __name__ == "__main__":
    main()
