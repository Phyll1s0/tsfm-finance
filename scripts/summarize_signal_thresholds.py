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
        description="Summarize threshold-conditioned directional success from rolling forecast returns."
    )
    parser.add_argument(
        "--directions",
        default=str(PROJECT_ROOT / "results" / "metrics" / "yfinance_log_close_h5_directions.csv"),
        help="CSV produced by scripts/run_yfinance_chronos_eval.py.",
    )
    parser.add_argument(
        "--thresholds",
        type=float,
        nargs="+",
        default=[0.0, 0.0025, 0.005, 0.01, 0.02],
        help="Absolute predicted-return thresholds. For log targets these are log-return units.",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Output CSV path. Defaults to results/metrics/<directions_stem>_thresholds.csv.",
    )
    return parser.parse_args()


def _safe_mean(values: pd.Series) -> float:
    clean = values.dropna()
    if clean.empty:
        return float("nan")
    return float(clean.mean())


def summarize_thresholds(directions: pd.DataFrame, thresholds: list[float]) -> pd.DataFrame:
    required = {"model", "true_return", "pred_return"}
    missing = required - set(directions.columns)
    if missing:
        raise ValueError(f"directions CSV is missing columns: {sorted(missing)}")

    rows: list[dict] = []
    data = directions.copy()
    data["true_return"] = pd.to_numeric(data["true_return"], errors="coerce")
    data["pred_return"] = pd.to_numeric(data["pred_return"], errors="coerce")
    data = data.dropna(subset=["true_return", "pred_return"])
    data = data[data["pred_return"] != 0]

    for model, frame in data.groupby("model", sort=False):
        total = len(frame)
        for threshold in thresholds:
            selected = frame[frame["pred_return"].abs() >= threshold].copy()
            selected_count = len(selected)
            if selected_count:
                selected["strategy_return"] = np.sign(selected["pred_return"]) * selected["true_return"]
                selected["direction_correct"] = selected["strategy_return"] > 0
                long = selected[selected["pred_return"] > 0]
                short = selected[selected["pred_return"] < 0]
                success_rate = float(selected["direction_correct"].mean())
            else:
                selected["strategy_return"] = pd.Series(dtype=float)
                long = selected
                short = selected
                success_rate = float("nan")

            rows.append(
                {
                    "model": model,
                    "threshold": threshold,
                    "total_nonzero_predictions": total,
                    "signal_count": selected_count,
                    "coverage": selected_count / total if total else float("nan"),
                    "success_rate": success_rate,
                    "avg_strategy_return": _safe_mean(selected.get("strategy_return", pd.Series(dtype=float))),
                    "avg_true_return_when_signaled": _safe_mean(selected.get("true_return", pd.Series(dtype=float))),
                    "avg_abs_pred_return_when_signaled": _safe_mean(
                        selected.get("pred_return", pd.Series(dtype=float)).abs()
                    ),
                    "long_count": len(long),
                    "long_success_rate": _safe_mean(
                        (np.sign(long["true_return"]) == 1).astype(float) if len(long) else pd.Series(dtype=float)
                    ),
                    "short_count": len(short),
                    "short_success_rate": _safe_mean(
                        (np.sign(short["true_return"]) == -1).astype(float) if len(short) else pd.Series(dtype=float)
                    ),
                }
            )
    return pd.DataFrame(rows)


def main() -> None:
    args = parse_args()
    directions_path = Path(args.directions)
    directions = pd.read_csv(directions_path)
    summary = summarize_thresholds(directions, args.thresholds)

    if args.output is None:
        output_path = directions_path.with_name(f"{directions_path.stem}_thresholds.csv")
    else:
        output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(output_path, index=False)

    print(summary.to_string(index=False))
    print(f"Saved threshold summary: {output_path}")


if __name__ == "__main__":
    main()
