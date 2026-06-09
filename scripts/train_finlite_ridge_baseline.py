from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(PROJECT_ROOT / ".cache" / "matplotlib"))

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from tsfm_finance.data.features import finlite_feature_columns
from tsfm_finance.evaluation.metrics import mae, rmse


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a lightweight Ridge baseline on FinLite OHLCV features.")
    parser.add_argument(
        "--features",
        default=str(PROJECT_ROOT / "data" / "processed" / "yfinance_finlite_stock_features.csv"),
    )
    parser.add_argument("--horizon", type=int, default=5)
    parser.add_argument("--alphas", type=float, nargs="+", default=[0.01, 0.1, 1.0, 10.0, 100.0])
    parser.add_argument("--model-name", default="finlite_ridge")
    parser.add_argument(
        "--target-transform",
        choices=["raw", "cross_sectional_demean", "cross_sectional_zscore"],
        default="raw",
        help="Train on raw future returns or cross-sectional relative labels by origin date.",
    )
    parser.add_argument(
        "--output-prefix",
        default=None,
        help="Defaults to finlite_ridge_h<horizon>.",
    )
    parser.add_argument(
        "--fit-splits",
        nargs="+",
        default=None,
        help="Splits used to fit the final model. Defaults to train val for backward compatibility.",
    )
    parser.add_argument(
        "--eval-splits",
        nargs="+",
        default=["test"],
        help="Splits to output predictions for. Defaults to test.",
    )
    return parser.parse_args()


def add_training_target(data: pd.DataFrame, transform: str) -> pd.DataFrame:
    data = data.copy()
    if transform == "raw":
        data["train_target"] = data["target"]
        return data

    grouped = data.groupby("date")["target"]
    center = grouped.transform("mean")
    if transform == "cross_sectional_demean":
        data["train_target"] = data["target"] - center
        return data

    scale = grouped.transform(lambda values: values.std(ddof=0)).replace(0, np.nan)
    data["train_target"] = ((data["target"] - center) / scale).fillna(0.0)
    return data


def evaluate_rows(
    frame: pd.DataFrame,
    pred: np.ndarray,
    model_name: str,
    alpha: float,
    split: str,
    target_transform: str,
) -> tuple[list[dict], list[dict]]:
    true = frame["target"].to_numpy(dtype=float)
    pred = np.asarray(pred, dtype=float)
    direction_mask = pred != 0
    if direction_mask.any():
        directional_accuracy = float((np.sign(true[direction_mask]) == np.sign(pred[direction_mask])).mean())
        sample_count = int(direction_mask.sum())
    else:
        directional_accuracy = float("nan")
        sample_count = 0

    summary_rows = [
        {
            "split": split,
            "model": model_name,
            "alpha": alpha,
            "mae": mae(true, pred),
            "rmse": rmse(true, pred),
            "directional_accuracy": directional_accuracy,
            "sample_count": sample_count,
            "avg_true_return": float(np.mean(true)),
            "avg_pred_return": float(np.mean(pred)),
            "target_transform": target_transform,
        }
    ]
    direction_rows = []
    for row, pred_value, true_value in zip(frame.itertuples(index=False), pred, true, strict=True):
        direction_rows.append(
            {
                "split": split,
                "symbol": row.symbol,
                "origin_date": row.date,
                "model": model_name,
                "alpha": alpha,
                "true_return": true_value,
                "pred_return": pred_value,
                "direction_correct": np.sign(true_value) == np.sign(pred_value) if pred_value != 0 else np.nan,
                "target_transform": target_transform,
            }
        )
    return summary_rows, direction_rows


def main() -> None:
    args = parse_args()
    features = pd.read_csv(args.features)
    target_col = f"target_return_{args.horizon}"
    if target_col not in features.columns:
        raise SystemExit(f"Missing target column: {target_col}")

    feature_cols = [col for col in finlite_feature_columns() if col in features.columns]
    data = features.dropna(subset=feature_cols + [target_col]).copy()
    data = data.rename(columns={target_col: "target"})
    data = add_training_target(data, args.target_transform)

    train = data[data["split"] == "train"].copy()
    val = data[data["split"] == "val"].copy()
    test = data[data["split"] == "test"].copy()
    if train.empty or val.empty or test.empty:
        raise SystemExit("Expected non-empty train/val/test splits.")

    x_train = train[feature_cols]
    y_train = train["train_target"]
    x_val = val[feature_cols]
    y_val = val["train_target"]

    val_scores: list[tuple[float, float]] = []
    for alpha in args.alphas:
        model = make_pipeline(StandardScaler(), Ridge(alpha=alpha))
        model.fit(x_train, y_train)
        pred_val = model.predict(x_val)
        val_scores.append((alpha, mae(y_val, pred_val)))
    best_alpha, _ = min(val_scores, key=lambda item: item[1])

    split_frames = {"train": train, "val": val, "test": test}
    fit_splits = args.fit_splits or ["train", "val"]
    mean_baseline_name = "train_val_mean_return" if fit_splits == ["train", "val"] else "fit_mean_return"
    fit_frames = [split_frames[split] for split in fit_splits if split in split_frames]
    if not fit_frames:
        raise SystemExit(f"No valid fit splits selected: {fit_splits}")
    fit_data = pd.concat(fit_frames, ignore_index=True)

    final_model = make_pipeline(StandardScaler(), Ridge(alpha=best_alpha))
    final_model.fit(fit_data[feature_cols], fit_data["train_target"])

    model_name = args.model_name

    summary_rows: list[dict] = []
    direction_rows: list[dict] = []
    for split in args.eval_splits:
        if split not in split_frames:
            raise SystemExit(f"Unknown eval split: {split}")
        eval_frame = split_frames[split]
        if eval_frame.empty:
            continue
        eval_pred = final_model.predict(eval_frame[feature_cols])
        zero_pred = np.zeros(len(eval_frame), dtype=float)
        mean_pred = np.full(len(eval_frame), float(fit_data["target"].mean()), dtype=float)
        for name, pred in [
            (model_name, eval_pred),
            ("zero_return", zero_pred),
            (mean_baseline_name, mean_pred),
        ]:
            rows, directions = evaluate_rows(
                eval_frame,
                pred,
                name,
                best_alpha if name == model_name else np.nan,
                split,
                args.target_transform if name == model_name else "raw",
            )
            summary_rows.extend(rows)
            direction_rows.extend(directions)

    prefix = args.output_prefix or f"finlite_ridge_h{args.horizon}"
    metrics_dir = PROJECT_ROOT / "results" / "metrics"
    forecasts_dir = PROJECT_ROOT / "results" / "forecasts"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    forecasts_dir.mkdir(parents=True, exist_ok=True)

    summary = pd.DataFrame(summary_rows).sort_values("mae")
    directions = pd.DataFrame(direction_rows)
    forecasts = directions.rename(columns={"origin_date": "timestamp", "true_return": "actual", "pred_return": "forecast"})
    forecasts = forecasts[["split", "symbol", "timestamp", "model", "actual", "forecast"]]

    summary_path = metrics_dir / f"{prefix}_summary.csv"
    directions_path = metrics_dir / f"{prefix}_directions.csv"
    forecasts_path = forecasts_dir / f"{prefix}_forecasts.csv"
    summary.to_csv(summary_path, index=False)
    directions.to_csv(directions_path, index=False)
    forecasts.to_csv(forecasts_path, index=False)

    print(f"Best alpha: {best_alpha}")
    print(summary.to_string(index=False))
    print(f"Saved summary: {summary_path}")
    print(f"Saved directions: {directions_path}")


if __name__ == "__main__":
    main()
