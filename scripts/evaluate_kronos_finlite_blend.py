from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(PROJECT_ROOT / ".cache" / "matplotlib"))

import numpy as np
import pandas as pd

SCRIPTS_ROOT = PROJECT_ROOT / "scripts"
if str(SCRIPTS_ROOT) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_ROOT))

from summarize_rank_ic import summarize_by_model, summarize_rank_ic


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Blend calendar-aligned Kronos forecasts with out-of-sample FinLite predictions "
            "for a cross-sectional reranking diagnostic."
        )
    )
    parser.add_argument(
        "--kronos-directions",
        default=str(
            PROJECT_ROOT
            / "results"
            / "metrics"
            / "yfinance_china_ai_kronos_mini_calendar_h5_test2024_directions.csv"
        ),
    )
    parser.add_argument(
        "--finlite-directions",
        default=str(
            PROJECT_ROOT
            / "results"
            / "metrics"
            / "finlite_ridge_cs_demean_china_ai_oos_h5_directions.csv"
        ),
    )
    parser.add_argument("--kronos-model", default="NeoQuasar/Kronos-mini")
    parser.add_argument("--finlite-model", default="finlite_ridge_cs_demean_china_ai_oos")
    parser.add_argument(
        "--weights",
        type=float,
        nargs="+",
        default=[0.0, 0.25, 0.5, 0.75, 1.0],
        help="Kronos rank-signal weights. 0.0 is FinLite-only, 1.0 is Kronos-only.",
    )
    parser.add_argument("--min-assets", type=int, default=5)
    parser.add_argument("--long-short-fraction", type=float, default=0.2)
    parser.add_argument("--output-prefix", default="kronos_finlite_blend_china_ai_h5_test2024")
    return parser.parse_args()


def _rank_signal(values: pd.Series) -> pd.Series:
    numeric = pd.to_numeric(values, errors="coerce")
    if len(numeric) <= 1 or numeric.nunique(dropna=True) <= 1:
        return pd.Series(np.zeros(len(numeric), dtype=float), index=values.index)
    ranks = numeric.rank(method="average")
    return 2.0 * (ranks - 1.0) / (len(numeric) - 1.0) - 1.0


def load_aligned_inputs(
    kronos_path: Path,
    finlite_path: Path,
    kronos_model: str,
    finlite_model: str,
) -> pd.DataFrame:
    kronos = pd.read_csv(kronos_path)
    finlite = pd.read_csv(finlite_path)

    kronos = kronos[kronos["model"] == kronos_model].copy()
    finlite = finlite[finlite["model"] == finlite_model].copy()
    if kronos.empty:
        raise SystemExit(f"No Kronos rows found for model: {kronos_model}")
    if finlite.empty:
        raise SystemExit(f"No FinLite rows found for model: {finlite_model}")

    kronos["context_end"] = pd.to_datetime(kronos["context_end"]).dt.strftime("%Y-%m-%d")
    kronos["target_start"] = pd.to_datetime(kronos["target_start"]).dt.strftime("%Y-%m-%d")
    kronos["target_end"] = pd.to_datetime(kronos["target_end"]).dt.strftime("%Y-%m-%d")
    finlite["origin_date"] = pd.to_datetime(finlite["origin_date"]).dt.strftime("%Y-%m-%d")

    kronos = kronos.rename(
        columns={
            "true_return": "kronos_true_return",
            "pred_return": "kronos_pred_return",
            "model": "kronos_model",
        }
    )
    finlite = finlite.rename(
        columns={
            "split": "finlite_split",
            "true_return": "finlite_true_return",
            "pred_return": "finlite_pred_return",
            "model": "finlite_model",
        }
    )

    keep_kronos = [
        "symbol",
        "window_id",
        "context_start",
        "context_end",
        "target_start",
        "target_end",
        "kronos_model",
        "kronos_true_return",
        "kronos_pred_return",
    ]
    keep_finlite = [
        "symbol",
        "origin_date",
        "finlite_split",
        "finlite_model",
        "finlite_true_return",
        "finlite_pred_return",
    ]
    missing_kronos = set(keep_kronos) - set(kronos.columns)
    missing_finlite = set(keep_finlite) - set(finlite.columns)
    if missing_kronos:
        raise SystemExit(f"Kronos directions missing columns: {sorted(missing_kronos)}")
    if missing_finlite:
        raise SystemExit(f"FinLite directions missing columns: {sorted(missing_finlite)}")

    merged = kronos[keep_kronos].merge(
        finlite[keep_finlite],
        left_on=["symbol", "context_end"],
        right_on=["symbol", "origin_date"],
        how="inner",
        validate="many_to_one",
    )
    merged["true_return"] = pd.to_numeric(merged["kronos_true_return"], errors="coerce")
    merged["kronos_pred_return"] = pd.to_numeric(merged["kronos_pred_return"], errors="coerce")
    merged["finlite_pred_return"] = pd.to_numeric(merged["finlite_pred_return"], errors="coerce")
    merged = merged.dropna(subset=["true_return", "kronos_pred_return", "finlite_pred_return"])
    return merged


def build_blend_directions(merged: pd.DataFrame, weights: list[float]) -> pd.DataFrame:
    rows: list[dict] = []
    for window_id, frame in merged.groupby("window_id", sort=True):
        frame = frame.copy()
        frame["kronos_rank_signal"] = _rank_signal(frame["kronos_pred_return"])
        frame["finlite_rank_signal"] = _rank_signal(frame["finlite_pred_return"])

        for weight in weights:
            if not 0.0 <= weight <= 1.0:
                raise SystemExit(f"Blend weight must be in [0, 1]: {weight}")
            signal = weight * frame["kronos_rank_signal"] + (1.0 - weight) * frame["finlite_rank_signal"]
            model_name = f"blend_kronos_{weight:.2f}_finlite_{1.0 - weight:.2f}"
            for row, pred_value in zip(frame.itertuples(index=False), signal.to_numpy(dtype=float), strict=True):
                rows.append(
                    {
                        "symbol": row.symbol,
                        "window_id": window_id,
                        "context_end": row.context_end,
                        "target_start": row.target_start,
                        "target_end": row.target_end,
                        "finlite_split": row.finlite_split,
                        "model": model_name,
                        "true_return": row.true_return,
                        "pred_return": pred_value,
                        "kronos_pred_return": row.kronos_pred_return,
                        "finlite_pred_return": row.finlite_pred_return,
                        "kronos_rank_signal": row.kronos_rank_signal,
                        "finlite_rank_signal": row.finlite_rank_signal,
                        "direction_correct": (
                            np.sign(row.true_return) == np.sign(pred_value) if pred_value != 0 else np.nan
                        ),
                    }
                )
    return pd.DataFrame(rows)


def main() -> None:
    args = parse_args()
    metrics_dir = PROJECT_ROOT / "results" / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)

    merged = load_aligned_inputs(
        kronos_path=Path(args.kronos_directions),
        finlite_path=Path(args.finlite_directions),
        kronos_model=args.kronos_model,
        finlite_model=args.finlite_model,
    )
    if merged.empty:
        raise SystemExit("No rows could be aligned on symbol + Kronos context_end / FinLite origin_date.")

    directions = build_blend_directions(merged, args.weights)
    rank_ic_rows = summarize_rank_ic(
        directions=directions,
        group_col="window_id",
        min_assets=args.min_assets,
        long_short_fraction=args.long_short_fraction,
    )
    summary = summarize_by_model(rank_ic_rows)

    merged_path = metrics_dir / f"{args.output_prefix}_aligned_inputs.csv"
    directions_path = metrics_dir / f"{args.output_prefix}_directions.csv"
    rank_ic_path = metrics_dir / f"{args.output_prefix}_rankic.csv"
    summary_path = metrics_dir / f"{args.output_prefix}_rankic_summary.csv"

    merged.to_csv(merged_path, index=False)
    directions.to_csv(directions_path, index=False)
    rank_ic_rows.to_csv(rank_ic_path, index=False)
    summary.to_csv(summary_path, index=False)

    print(
        f"Aligned {len(merged)} symbol-window rows across "
        f"{merged['window_id'].nunique()} calendar windows."
    )
    print(summary.to_string(index=False))
    print(f"Saved aligned inputs: {merged_path}")
    print(f"Saved blend directions: {directions_path}")
    print(f"Saved blend RankIC: {rank_ic_path}")
    print(f"Saved blend summary: {summary_path}")


if __name__ == "__main__":
    main()
