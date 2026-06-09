from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(PROJECT_ROOT / ".cache" / "matplotlib"))

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from tsfm_finance.data.features import finlite_feature_columns
from tsfm_finance.evaluation.metrics import mae, rmse


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train sklearn baselines on FinLite financial features.")
    parser.add_argument(
        "--features",
        default=str(PROJECT_ROOT / "data" / "processed" / "yfinance_finlite_stock_features.csv"),
    )
    parser.add_argument("--horizon", type=int, default=5)
    parser.add_argument("--estimator", choices=["ridge", "hgb", "random_forest"], default="hgb")
    parser.add_argument(
        "--target-transform",
        choices=["raw", "cross_sectional_demean", "cross_sectional_zscore"],
        default="cross_sectional_demean",
    )
    parser.add_argument("--model-name", default=None)
    parser.add_argument("--output-prefix", default=None)
    parser.add_argument("--seed", type=int, default=7)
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


def build_estimator(name: str, seed: int):
    if name == "ridge":
        return make_pipeline(StandardScaler(), Ridge(alpha=0.01))
    if name == "random_forest":
        return RandomForestRegressor(
            n_estimators=240,
            max_depth=6,
            min_samples_leaf=20,
            random_state=seed,
            n_jobs=-1,
        )
    return HistGradientBoostingRegressor(
        max_iter=260,
        learning_rate=0.035,
        max_leaf_nodes=15,
        min_samples_leaf=30,
        l2_regularization=0.01,
        random_state=seed,
    )


def evaluate_rows(frame: pd.DataFrame, pred: np.ndarray, model_name: str, split: str, target_transform: str):
    true = frame["target"].to_numpy(dtype=float)
    pred = np.asarray(pred, dtype=float)
    direction_mask = pred != 0
    directional_accuracy = (
        float((np.sign(true[direction_mask]) == np.sign(pred[direction_mask])).mean())
        if direction_mask.any()
        else float("nan")
    )
    summary_rows = [
        {
            "split": split,
            "model": model_name,
            "mae": mae(true, pred),
            "rmse": rmse(true, pred),
            "directional_accuracy": directional_accuracy,
            "sample_count": int(direction_mask.sum()),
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

    train_val = data[data["split"].isin(["train", "val"])].copy()
    test = data[data["split"] == "test"].copy()
    if train_val.empty or test.empty:
        raise SystemExit("Expected non-empty train/val and test splits.")

    model = build_estimator(args.estimator, args.seed)
    model.fit(train_val[feature_cols], train_val["train_target"])
    pred = model.predict(test[feature_cols])

    model_name = args.model_name or f"finlite_{args.estimator}_{args.target_transform}"
    zero_pred = np.zeros(len(test), dtype=float)
    mean_pred = np.full(len(test), float(train_val["target"].mean()), dtype=float)

    summary_rows: list[dict] = []
    direction_rows: list[dict] = []
    for name, values, transform in [
        (model_name, pred, args.target_transform),
        ("zero_return", zero_pred, "raw"),
        ("train_val_mean_return", mean_pred, "raw"),
    ]:
        rows, directions = evaluate_rows(test, values, name, "test", transform)
        summary_rows.extend(rows)
        direction_rows.extend(directions)

    prefix = args.output_prefix or f"{model_name}_h{args.horizon}"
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

    print(summary.to_string(index=False))
    print(f"Saved summary: {summary_path}")
    print(f"Saved directions: {directions_path}")


if __name__ == "__main__":
    main()
