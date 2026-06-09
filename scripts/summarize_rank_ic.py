from __future__ import annotations

import argparse
import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(PROJECT_ROOT / ".cache" / "matplotlib"))

import numpy as np
import pandas as pd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Summarize cross-sectional RankIC and long-short spreads from rolling forecast returns."
    )
    parser.add_argument(
        "--directions",
        default=str(PROJECT_ROOT / "results" / "metrics" / "yfinance_log_return_h5_directions.csv"),
        help="CSV produced by scripts/run_yfinance_chronos_eval.py or scripts/run_yfinance_kronos_eval.py.",
    )
    parser.add_argument(
        "--symbols",
        nargs="+",
        default=None,
        help="Optional symbol universe to keep. Useful for stock-only RankIC.",
    )
    parser.add_argument(
        "--exclude-symbols",
        nargs="+",
        default=None,
        help="Optional symbols to remove from the RankIC universe.",
    )
    parser.add_argument(
        "--group-by",
        choices=["auto", "window_id", "target_end", "origin_date", "date"],
        default="auto",
        help="Cross-sectional grouping key. 'auto' uses target_end when available, otherwise window_id.",
    )
    parser.add_argument(
        "--min-assets",
        type=int,
        default=3,
        help="Minimum number of assets required to compute a cross-sectional RankIC for one group.",
    )
    parser.add_argument(
        "--long-short-fraction",
        type=float,
        default=0.2,
        help="Fraction of assets used in each side of the top-minus-bottom spread.",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Window-level output CSV. Defaults to results/metrics/<directions_stem>_rankic.csv.",
    )
    parser.add_argument(
        "--summary-output",
        default=None,
        help="Model-level output CSV. Defaults to results/metrics/<directions_stem>_rankic_summary.csv.",
    )
    return parser.parse_args()


def _resolve_group_col(directions: pd.DataFrame, requested: str) -> str:
    if requested == "auto":
        for candidate in ("target_end", "origin_date", "date", "window_id"):
            if candidate in directions.columns:
                return candidate
        raise ValueError("Could not resolve a grouping column from directions CSV.")
    return requested


def _directional_accuracy(frame: pd.DataFrame) -> float:
    clean = frame[(frame["true_return"] != 0) & (frame["pred_return"] != 0)]
    if clean.empty:
        return float("nan")
    return float((np.sign(clean["true_return"]) == np.sign(clean["pred_return"])).mean())


def _rank_ic(frame: pd.DataFrame) -> float:
    if frame["true_return"].nunique(dropna=True) < 2 or frame["pred_return"].nunique(dropna=True) < 2:
        return float("nan")
    true_rank = frame["true_return"].rank(method="average")
    pred_rank = frame["pred_return"].rank(method="average")
    return float(true_rank.corr(pred_rank, method="pearson"))


def _long_short_stats(frame: pd.DataFrame, fraction: float) -> dict[str, float]:
    if frame["pred_return"].nunique(dropna=True) < 2:
        return {
            "side_count": 0,
            "top_mean_true_return": float("nan"),
            "bottom_mean_true_return": float("nan"),
            "long_short_spread": float("nan"),
            "top_positive_rate": float("nan"),
            "bottom_negative_rate": float("nan"),
        }

    ordered = frame.sort_values("pred_return", ascending=False)
    side_count = max(1, int(np.floor(len(ordered) * fraction)))
    top = ordered.head(side_count)
    bottom = ordered.tail(side_count)
    top_mean = float(top["true_return"].mean())
    bottom_mean = float(bottom["true_return"].mean())
    return {
        "side_count": side_count,
        "top_mean_true_return": top_mean,
        "bottom_mean_true_return": bottom_mean,
        "long_short_spread": top_mean - bottom_mean,
        "top_positive_rate": float((top["true_return"] > 0).mean()),
        "bottom_negative_rate": float((bottom["true_return"] < 0).mean()),
    }


def summarize_rank_ic(
    directions: pd.DataFrame,
    group_col: str,
    min_assets: int,
    long_short_fraction: float,
) -> pd.DataFrame:
    required = {"symbol", "model", group_col, "true_return", "pred_return"}
    missing = required - set(directions.columns)
    if missing:
        raise ValueError(f"directions CSV is missing columns: {sorted(missing)}")
    if not 0 < long_short_fraction <= 0.5:
        raise ValueError("long_short_fraction must be in (0, 0.5]")

    data = directions.copy()
    data["true_return"] = pd.to_numeric(data["true_return"], errors="coerce")
    data["pred_return"] = pd.to_numeric(data["pred_return"], errors="coerce")
    data = data.dropna(subset=["symbol", "model", group_col, "true_return", "pred_return"])

    rows: list[dict] = []
    for (model, group_value), frame in data.groupby(["model", group_col], sort=False):
        frame = frame.drop_duplicates(subset=["symbol"], keep="last")
        asset_count = len(frame)
        if asset_count < min_assets:
            continue
        spread_stats = _long_short_stats(frame, long_short_fraction)
        rows.append(
            {
                "model": model,
                "group_col": group_col,
                "group_value": group_value,
                "asset_count": asset_count,
                "rank_ic": _rank_ic(frame),
                "directional_accuracy": _directional_accuracy(frame),
                **spread_stats,
            }
        )
    return pd.DataFrame(rows)


def summarize_by_model(rank_ic_rows: pd.DataFrame) -> pd.DataFrame:
    if rank_ic_rows.empty:
        return pd.DataFrame(
            columns=[
                "model",
                "window_count",
                "valid_rank_ic_count",
                "mean_rank_ic",
                "median_rank_ic",
                "positive_rank_ic_rate",
                "rank_ic_ir",
                "mean_long_short_spread",
                "mean_directional_accuracy",
                "mean_asset_count",
            ]
        )

    def information_ratio(values: pd.Series) -> float:
        clean = values.dropna()
        std = clean.std(ddof=1)
        if clean.empty or pd.isna(std) or std == 0:
            return float("nan")
        return float(clean.mean() / std)

    summary = (
        rank_ic_rows.groupby("model", as_index=False)
        .agg(
            window_count=("rank_ic", "size"),
            valid_rank_ic_count=("rank_ic", "count"),
            mean_rank_ic=("rank_ic", "mean"),
            median_rank_ic=("rank_ic", "median"),
            positive_rank_ic_rate=("rank_ic", lambda x: float((x.dropna() > 0).mean()) if len(x.dropna()) else np.nan),
            rank_ic_ir=("rank_ic", information_ratio),
            mean_long_short_spread=("long_short_spread", "mean"),
            mean_directional_accuracy=("directional_accuracy", "mean"),
            mean_asset_count=("asset_count", "mean"),
        )
        .sort_values("mean_rank_ic", ascending=False, na_position="last")
    )
    return summary


def main() -> None:
    args = parse_args()
    directions_path = Path(args.directions)
    directions = pd.read_csv(directions_path)

    if args.symbols is not None:
        directions = directions[directions["symbol"].isin(args.symbols)].copy()
    if args.exclude_symbols is not None:
        directions = directions[~directions["symbol"].isin(args.exclude_symbols)].copy()

    group_col = _resolve_group_col(directions, args.group_by)
    rank_ic_rows = summarize_rank_ic(
        directions=directions,
        group_col=group_col,
        min_assets=args.min_assets,
        long_short_fraction=args.long_short_fraction,
    )
    summary = summarize_by_model(rank_ic_rows)

    if args.output is None:
        output_path = directions_path.with_name(f"{directions_path.stem}_rankic.csv")
    else:
        output_path = Path(args.output)
    if args.summary_output is None:
        summary_path = directions_path.with_name(f"{directions_path.stem}_rankic_summary.csv")
    else:
        summary_path = Path(args.summary_output)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    rank_ic_rows.to_csv(output_path, index=False)
    summary.to_csv(summary_path, index=False)

    print(summary.to_string(index=False))
    print(f"Saved window RankIC: {output_path}")
    print(f"Saved model summary: {summary_path}")


if __name__ == "__main__":
    main()
