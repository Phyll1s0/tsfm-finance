from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
METRICS = PROJECT_ROOT / "results" / "metrics"

CONFIGS = {
    "d16_tiny": "p60_patchtst_tiny_robust_all_a_300_h5_h20_h30_ctx60_p15s15_dm16_l1",
    "dm32": "p60_patchtst_capacity_dm32_l1_rank0_e1_all_a_300_h5_h20_h30_ctx60_p15s15",
    "date_rank_finetune": "p60_patchtst_date_rank_finetune_from_random_all_a_300_h5_h20_h30_ctx60_p15s15_dm16_l1_rw0003_lr2e4",
}
QUANTILES = [0.1, 0.5, 0.9]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="P60.3a residual quantile calibration and WQL audit.")
    parser.add_argument("--metrics-dir", type=Path, default=METRICS)
    parser.add_argument("--output-prefix", default="p60_probabilistic_quantile_calibration")
    parser.add_argument("--seeds", type=int, nargs="+", default=[7, 42, 2026])
    parser.add_argument("--quantiles", type=float, nargs="+", default=QUANTILES)
    return parser.parse_args()


def fmt(value: object, digits: int = 6) -> str:
    if value is None or pd.isna(value):
        return "nan"
    if isinstance(value, (float, np.floating)):
        return f"{float(value):.{digits}g}"
    return str(value)


def markdown_table(frame: pd.DataFrame, columns: list[str]) -> str:
    if frame.empty:
        return "(empty)"
    lines = ["|" + "|".join(columns) + "|", "|" + "|".join(["---"] * len(columns)) + "|"]
    for _, row in frame[columns].iterrows():
        lines.append("|" + "|".join(fmt(row[col]) for col in columns) + "|")
    return "\n".join(lines)


def load_seed_directions(metrics_dir: Path, label: str, prefix: str, seeds: list[int]) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    usecols = ["split", "symbol", "origin_date", "horizon", "true_return", "pred_score"]
    for seed in seeds:
        path = metrics_dir / f"{prefix}_seed{seed}_directions.csv"
        if not path.exists():
            raise FileNotFoundError(path)
        frame = pd.read_csv(path, usecols=usecols)
        frame.insert(0, "seed", int(seed))
        frame.insert(0, "config_label", label)
        frame["origin_date"] = pd.to_datetime(frame["origin_date"], errors="coerce")
        frame["horizon"] = pd.to_numeric(frame["horizon"], errors="coerce").astype(int)
        frame["true_return"] = pd.to_numeric(frame["true_return"], errors="coerce")
        frame["pred_score"] = pd.to_numeric(frame["pred_score"], errors="coerce")
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def build_rank_score_ensemble(seed_frame: pd.DataFrame) -> pd.DataFrame:
    keys = ["config_label", "split", "seed", "origin_date", "horizon"]
    ranked = seed_frame.copy()
    ranked["rank_score"] = ranked.groupby(keys, sort=False)["pred_score"].rank(method="average", pct=True) - 0.5
    ensemble = (
        ranked.groupby(["config_label", "split", "symbol", "origin_date", "horizon"], as_index=False)
        .agg(true_return=("true_return", "mean"), rank_score=("rank_score", "mean"), seed_count=("seed", "nunique"))
    )
    return ensemble.replace([np.inf, -np.inf], np.nan).dropna(subset=["true_return", "rank_score"])


def fit_affine(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    valid = np.isfinite(x) & np.isfinite(y)
    x = x[valid].astype(float)
    y = y[valid].astype(float)
    if len(x) < 3 or float(np.std(x)) == 0.0:
        return float(np.nanmean(y)) if len(y) else 0.0, 0.0
    slope, intercept = np.polyfit(x, y, deg=1)
    return float(intercept), float(slope)


def pinball_loss(y: np.ndarray, qhat: np.ndarray, quantile: float) -> np.ndarray:
    err = y - qhat
    return np.maximum(quantile * err, (quantile - 1.0) * err)


def weighted_quantile_loss(y: np.ndarray, qhat: np.ndarray, quantile: float) -> float:
    denom = float(np.sum(np.abs(y)))
    if denom <= 0 or not np.isfinite(denom):
        return float("nan")
    return float(2.0 * np.sum(pinball_loss(y, qhat, quantile)) / denom)


def evaluate_quantile_model(frame: pd.DataFrame, quantiles: list[float]) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for (config_label, horizon), group in frame.groupby(["config_label", "horizon"], sort=True):
        train = group[group["split"].astype(str) == "val"].copy()
        test = group[group["split"].astype(str) == "test"].copy()
        if train.empty or test.empty:
            continue
        intercept, slope = fit_affine(train["rank_score"].to_numpy(dtype=float), train["true_return"].to_numpy(dtype=float))
        train_point = intercept + slope * train["rank_score"].to_numpy(dtype=float)
        residuals = train["true_return"].to_numpy(dtype=float) - train_point
        residual_quantiles = {q: float(np.quantile(residuals, q)) for q in quantiles}
        eval_splits = {
            "val": (train["true_return"].to_numpy(dtype=float), train_point),
            "test": (
                test["true_return"].to_numpy(dtype=float),
                intercept + slope * test["rank_score"].to_numpy(dtype=float),
            ),
        }
        for split, (y, point) in eval_splits.items():
            for q in quantiles:
                qhat = point + residual_quantiles[q]
                losses = pinball_loss(y, qhat, q)
                rows.append(
                    {
                        "split": split,
                        "model": f"{config_label}_affine_residual_quantile",
                        "horizon": int(horizon),
                        "quantile": float(q),
                        "wql": weighted_quantile_loss(y, qhat, q),
                        "mean_pinball": float(np.mean(losses)),
                        "median_pinball": float(np.median(losses)),
                        "sample_count": int(len(y)),
                        "calibration_intercept": intercept,
                        "calibration_slope": slope,
                        "residual_quantile": residual_quantiles[q],
                    }
                )
            if 0.1 in quantiles and 0.9 in quantiles:
                q10 = point + residual_quantiles[0.1]
                q90 = point + residual_quantiles[0.9]
                rows.append(
                    {
                        "split": split,
                        "model": f"{config_label}_affine_residual_quantile",
                        "horizon": int(horizon),
                        "quantile": "coverage_0.1_0.9",
                        "wql": float("nan"),
                        "mean_pinball": float("nan"),
                        "median_pinball": float("nan"),
                        "sample_count": int(len(y)),
                        "calibration_intercept": intercept,
                        "calibration_slope": slope,
                        "residual_quantile": float("nan"),
                        "coverage": float(((y >= q10) & (y <= q90)).mean()),
                        "mean_interval_width": float(np.mean(q90 - q10)),
                    }
                )
    return pd.DataFrame(rows)


def evaluate_zero_baseline(frame: pd.DataFrame, quantiles: list[float]) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    base = frame[frame["config_label"].astype(str) == sorted(frame["config_label"].astype(str).unique())[0]].copy()
    for horizon, group in base.groupby("horizon", sort=True):
        train = group[group["split"].astype(str) == "val"].copy()
        test = group[group["split"].astype(str) == "test"].copy()
        if train.empty or test.empty:
            continue
        train_y = train["true_return"].to_numpy(dtype=float)
        residual_quantiles = {q: float(np.quantile(train_y, q)) for q in quantiles}
        eval_splits = {
            "val": train_y,
            "test": test["true_return"].to_numpy(dtype=float),
        }
        for split, y in eval_splits.items():
            for q in quantiles:
                qhat = np.full_like(y, residual_quantiles[q], dtype=float)
                losses = pinball_loss(y, qhat, q)
                rows.append(
                    {
                        "split": split,
                        "model": "zero_unconditional_quantile",
                        "horizon": int(horizon),
                        "quantile": float(q),
                        "wql": weighted_quantile_loss(y, qhat, q),
                        "mean_pinball": float(np.mean(losses)),
                        "median_pinball": float(np.median(losses)),
                        "sample_count": int(len(y)),
                        "calibration_intercept": 0.0,
                        "calibration_slope": 0.0,
                        "residual_quantile": residual_quantiles[q],
                    }
                )
            if 0.1 in quantiles and 0.9 in quantiles:
                q10 = np.full_like(y, residual_quantiles[0.1], dtype=float)
                q90 = np.full_like(y, residual_quantiles[0.9], dtype=float)
                rows.append(
                    {
                        "split": split,
                        "model": "zero_unconditional_quantile",
                        "horizon": int(horizon),
                        "quantile": "coverage_0.1_0.9",
                        "wql": float("nan"),
                        "mean_pinball": float("nan"),
                        "median_pinball": float("nan"),
                        "sample_count": int(len(y)),
                        "calibration_intercept": 0.0,
                        "calibration_slope": 0.0,
                        "residual_quantile": float("nan"),
                        "coverage": float(((y >= q10) & (y <= q90)).mean()),
                        "mean_interval_width": float(np.mean(q90 - q10)),
                    }
                )
    return pd.DataFrame(rows)


def summarize_wql(rows: pd.DataFrame) -> pd.DataFrame:
    numeric = rows[pd.to_numeric(rows["quantile"], errors="coerce").notna()].copy()
    return (
        numeric.groupby(["split", "model", "horizon"], as_index=False)
        .agg(mean_wql=("wql", "mean"), median_wql=("wql", "median"), mean_pinball=("mean_pinball", "mean"))
        .sort_values(["split", "horizon", "mean_wql", "model"])
    )


def write_report(path: Path, summary: pd.DataFrame, rows: pd.DataFrame) -> None:
    wql_cols = ["split", "model", "horizon", "mean_wql", "median_wql", "mean_pinball"]
    detail_cols = ["split", "model", "horizon", "quantile", "wql", "mean_pinball", "coverage", "mean_interval_width"]
    detail = rows.copy()
    if "coverage" not in detail:
        detail["coverage"] = np.nan
    if "mean_interval_width" not in detail:
        detail["mean_interval_width"] = np.nan
    lines = [
        "# P60.3a Probabilistic Quantile Calibration",
        "",
        "This is a lightweight Chronos/TimesFM-style probabilistic audit. It does not train a native probabilistic Transformer head yet.",
        "For each PatchTST ensemble, it maps validation rank scores to returns with an affine calibration, adds validation residual quantiles, and evaluates val/test WQL/pinball.",
        "",
        "## Mean WQL",
        "",
        markdown_table(summary, wql_cols),
        "",
        "## Quantile Details",
        "",
        markdown_table(detail.sort_values(["horizon", "model", "quantile"]), detail_cols),
        "",
        "## Interpretation",
        "",
        "- Lower WQL is better. The zero baseline uses unconditional validation return quantiles.",
        "- Validation WQL is in-sample for the residual quantiles, so it is used only for locked model selection; final claims should use test WQL.",
        "- This is a probabilistic calibration layer on top of rank scores, not a native Chronos-style sample-path decoder.",
        "- If calibrated PatchTST beats the zero baseline, the rank signal carries useful distributional information after calibration.",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    frames = [build_rank_score_ensemble(load_seed_directions(args.metrics_dir, label, prefix, args.seeds)) for label, prefix in CONFIGS.items()]
    ensemble = pd.concat(frames, ignore_index=True)
    model_rows = evaluate_quantile_model(ensemble, args.quantiles)
    zero_rows = evaluate_zero_baseline(ensemble, args.quantiles)
    rows = pd.concat([zero_rows, model_rows], ignore_index=True)
    summary = summarize_wql(rows)

    out_rows = args.metrics_dir / f"{args.output_prefix}_rows.csv"
    out_summary = args.metrics_dir / f"{args.output_prefix}_summary.csv"
    out_report = args.metrics_dir / f"{args.output_prefix}_report.md"
    rows.to_csv(out_rows, index=False, float_format="%.12g")
    summary.to_csv(out_summary, index=False, float_format="%.12g")
    write_report(out_report, summary, rows)
    print(f"wrote {out_rows}")
    print(f"wrote {out_summary}")
    print(f"wrote {out_report}")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
