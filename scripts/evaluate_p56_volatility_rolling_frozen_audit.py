from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(PROJECT_ROOT / ".cache" / "matplotlib"))

SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from tsfm_finance.data.features import finlite_feature_columns

from evaluate_p56_volatility_residual_calibration import (
    add_calibrated_predictions,
    build_eval_frame,
    choose_ridge_alpha,
    clean_features,
    mae_np,
    metric_row,
    safe_float,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="P56.4e frozen/rolling slice audit for volatility calibration."
    )
    parser.add_argument(
        "--features",
        default=str(PROJECT_ROOT / "data" / "processed" / "p51_all_a_300_features_h5_h20_h30.csv"),
    )
    parser.add_argument(
        "--transformer-directions",
        default=str(PROJECT_ROOT / "results" / "metrics" / "p56b_p51_all_a_300_volonly_patch_transformer_cuda_directions.csv"),
    )
    parser.add_argument("--horizons", type=int, nargs="+", default=[5, 20, 30])
    parser.add_argument("--ridge-alphas", type=float, nargs="+", default=[0.1, 1.0, 10.0, 100.0, 300.0])
    parser.add_argument("--stack-alphas", type=float, nargs="+", default=[0.01, 0.1, 1.0, 10.0])
    parser.add_argument("--min-assets-per-date", type=int, default=20)
    parser.add_argument("--output-prefix", default="p56e_volatility_frozen_slice_audit")
    return parser.parse_args()


def slice_label(date: pd.Timestamp) -> str:
    year = int(date.year)
    if date.month <= 6:
        return f"{year}H1"
    return f"{year}H2"


def add_test_slice(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    dates = pd.to_datetime(out["origin_date"], errors="coerce")
    out["test_slice"] = [slice_label(date) for date in dates]
    return out


def best_model_rows(summary: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for (horizon, test_slice), group in summary.groupby(["horizon", "test_slice"], sort=True):
        ridge = group[group["model"] == "ridge_kline_vol_final"]
        stack = group[group["model"] == "val_linear_stack"]
        blend = group[group["model"] == "ridge_transformer_blend"]
        if ridge.empty:
            continue
        ridge_row = ridge.iloc[0]
        for model_name, model_group in [("val_linear_stack", stack), ("ridge_transformer_blend", blend)]:
            if model_group.empty:
                continue
            model_row = model_group.iloc[0]
            rows.append(
                {
                    "horizon": int(horizon),
                    "test_slice": test_slice,
                    "model": model_name,
                    "model_mae": float(model_row["mae"]),
                    "ridge_mae": float(ridge_row["mae"]),
                    "mae_lift_vs_ridge": float(ridge_row["mae"] - model_row["mae"]),
                    "model_spearman": float(model_row["spearman"]),
                    "ridge_spearman": float(ridge_row["spearman"]),
                    "spearman_lift_vs_ridge": float(model_row["spearman"] - ridge_row["spearman"]),
                    "date_count": int(model_row["date_count"]),
                    "sample_count": int(model_row["sample_count"]),
                    "beats_ridge_mae": bool(float(model_row["mae"]) < float(ridge_row["mae"])),
                }
            )
    return pd.DataFrame(rows)


def stability_summary(slice_lifts: pd.DataFrame) -> pd.DataFrame:
    if slice_lifts.empty:
        return pd.DataFrame()
    rows: list[dict[str, object]] = []
    for (horizon, model), group in slice_lifts.groupby(["horizon", "model"], sort=True):
        rows.append(
            {
                "horizon": int(horizon),
                "model": model,
                "slice_count": int(len(group)),
                "mae_win_rate": float(group["beats_ridge_mae"].mean()),
                "mean_mae_lift_vs_ridge": float(group["mae_lift_vs_ridge"].mean()),
                "median_mae_lift_vs_ridge": float(group["mae_lift_vs_ridge"].median()),
                "worst_mae_lift_vs_ridge": float(group["mae_lift_vs_ridge"].min()),
                "mean_spearman_lift_vs_ridge": float(group["spearman_lift_vs_ridge"].mean()),
            }
        )
    return pd.DataFrame(rows)


def write_report(
    path: Path,
    slice_summary: pd.DataFrame,
    slice_lifts: pd.DataFrame,
    stable: pd.DataFrame,
    diagnostics: pd.DataFrame,
) -> None:
    lines = [
        "# P56.4e Frozen Slice Volatility Calibration Audit",
        "",
        "This audit freezes the validation-selected Ridge/Transformer calibration and evaluates it on half-year test slices. It checks whether the P56.4d MAE improvement is time-stable or only an aggregate accident.",
        "",
        "## Stability Summary",
        "",
        "| horizon | model | slices | MAE win rate | mean MAE lift | median MAE lift | worst MAE lift | mean Spearman lift |",
        "|---:|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in stable.to_dict("records"):
        lines.append(
            "| {horizon} | {model} | {slices} | {win:.3f} | {mean:.6f} | {median:.6f} | {worst:.6f} | {sp:.6f} |".format(
                horizon=int(row["horizon"]),
                model=row["model"],
                slices=int(row["slice_count"]),
                win=float(row["mae_win_rate"]),
                mean=float(row["mean_mae_lift_vs_ridge"]),
                median=float(row["median_mae_lift_vs_ridge"]),
                worst=float(row["worst_mae_lift_vs_ridge"]),
                sp=float(row["mean_spearman_lift_vs_ridge"]),
            )
        )
    lines.extend(
        [
            "",
            "## Slice Lift Vs Ridge",
            "",
            "| horizon | slice | model | model MAE | Ridge MAE | MAE lift | model Spearman | Ridge Spearman | Spearman lift | dates |",
            "|---:|---|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    ordered_lifts = slice_lifts.sort_values(["horizon", "test_slice", "model"]) if not slice_lifts.empty else slice_lifts
    for row in ordered_lifts.to_dict("records"):
        lines.append(
            "| {horizon} | {slice} | {model} | {model_mae:.6f} | {ridge_mae:.6f} | {lift:.6f} | {model_sp:.6f} | {ridge_sp:.6f} | {sp_lift:.6f} | {dates} |".format(
                horizon=int(row["horizon"]),
                slice=row["test_slice"],
                model=row["model"],
                model_mae=safe_float(row["model_mae"]),
                ridge_mae=safe_float(row["ridge_mae"]),
                lift=safe_float(row["mae_lift_vs_ridge"]),
                model_sp=safe_float(row["model_spearman"]),
                ridge_sp=safe_float(row["ridge_spearman"]),
                sp_lift=safe_float(row["spearman_lift_vs_ridge"]),
                dates=int(row["date_count"]),
            )
        )
    lines.extend(
        [
            "",
            "## Frozen Calibration Choices",
            "",
            "| horizon | method | parameter | value | val MAE |",
            "|---:|---|---|---|---:|",
        ]
    )
    for row in diagnostics.sort_values(["horizon", "method"]).to_dict("records"):
        lines.append(
            "| {horizon} | {method} | {parameter} | {value} | {val_mae:.6f} |".format(
                horizon=int(row["horizon"]),
                method=row["method"],
                parameter=row["parameter"],
                value=row["value"],
                val_mae=safe_float(row["val_mae"]),
            )
        )
    lines.extend(
        [
            "",
            "Interpretation:",
            "- Positive mean lift with high slice win rate supports writing the calibration as a benchmark improvement.",
            "- Negative worst-slice lift means the result should be reported with a regime caveat rather than as unconditional dominance.",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    features = pd.read_csv(args.features)
    features["symbol"] = features["symbol"].astype(str)
    features["date"] = pd.to_datetime(features["date"], errors="coerce")
    feature_cols = [col for col in finlite_feature_columns() if col in features.columns]
    if not feature_cols:
        raise ValueError("no FinLite feature columns found")
    transformer_path = Path(args.transformer_directions)

    summary_rows: list[dict[str, object]] = []
    diagnostics_rows: list[dict[str, object]] = []
    prediction_frames: list[pd.DataFrame] = []

    for horizon in args.horizons:
        horizon = int(horizon)
        target_col = f"target_realized_vol_{horizon}"
        if target_col not in features.columns:
            print(f"skip h{horizon}: missing {target_col}")
            continue
        clean = clean_features(features, feature_cols, target_col)
        train = clean[clean["split"].astype(str) == "train"].copy()
        val = build_eval_frame(clean, transformer_path, "val", horizon, args.min_assets_per_date)
        test = build_eval_frame(clean, transformer_path, "test", horizon, args.min_assets_per_date)
        if train.empty or val.empty or test.empty:
            print(f"skip h{horizon}: empty train/val/test after alignment")
            continue

        alpha, val_ridge_mae, train_ridge = choose_ridge_alpha(
            train,
            val,
            feature_cols,
            target_col,
            [float(alpha) for alpha in args.ridge_alphas],
        )
        train_val = pd.concat([train, clean[clean["split"].astype(str) == "val"].copy()], ignore_index=True)
        final_ridge = make_pipeline(StandardScaler(), Ridge(alpha=alpha))
        final_ridge.fit(train_val[feature_cols], train_val[target_col])
        val["pred_ridge_valbase"] = np.clip(train_ridge.predict(val[feature_cols]), a_min=0.0, a_max=None)
        test["pred_ridge_final"] = np.clip(final_ridge.predict(test[feature_cols]), a_min=0.0, a_max=None)
        val, test, cal_diag = add_calibrated_predictions(val, test, [float(alpha) for alpha in args.stack_alphas])
        for row in cal_diag:
            row["horizon"] = horizon
            diagnostics_rows.append(row)
        diagnostics_rows.append(
            {
                "horizon": horizon,
                "method": "ridge_kline_vol_final",
                "parameter": "ridge_alpha",
                "value": alpha,
                "val_mae": val_ridge_mae,
            }
        )
        test = add_test_slice(test)
        candidates = [
            ("ridge_kline_vol_final", "pred_ridge_final", val_ridge_mae, "Frozen Ridge K-line volatility baseline."),
            (
                "p56b_dedicated_vol_patch_transformer",
                "pred_transformer_vol",
                mae_np(val["true_volatility"].to_numpy(dtype=float), val["pred_transformer_vol"].to_numpy(dtype=float)),
                "Dedicated volatility-only Patch Transformer.",
            ),
            (
                "ridge_transformer_blend",
                "pred_ridge_transformer_blend",
                next(row["val_mae"] for row in cal_diag if row["method"] == "ridge_transformer_blend"),
                "Validation-selected Ridge/Transformer blend.",
            ),
            (
                "val_linear_stack",
                "pred_val_linear_stack",
                next(row["val_mae"] for row in cal_diag if row["method"] == "val_linear_stack"),
                "Regularized validation stack using Ridge, Transformer, rolling vol and residual features.",
            ),
        ]
        for test_slice, slice_frame in test.groupby("test_slice", sort=True):
            for model_id, pred_col, val_mae, note in candidates:
                row = metric_row(slice_frame, "test", model_id, horizon, pred_col, float(val_mae), note)
                row["test_slice"] = test_slice
                summary_rows.append(row)
        prediction_frames.append(test.assign(horizon=horizon))

    slice_summary = pd.DataFrame(summary_rows)
    diagnostics = pd.DataFrame(diagnostics_rows)
    predictions = pd.concat(prediction_frames, ignore_index=True) if prediction_frames else pd.DataFrame()
    slice_lifts = best_model_rows(slice_summary) if not slice_summary.empty else pd.DataFrame()
    stable = stability_summary(slice_lifts)

    metrics_dir = PROJECT_ROOT / "results" / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    summary_path = metrics_dir / f"{args.output_prefix}_slice_summary.csv"
    lifts_path = metrics_dir / f"{args.output_prefix}_slice_lifts.csv"
    stable_path = metrics_dir / f"{args.output_prefix}_stability_summary.csv"
    diagnostics_path = metrics_dir / f"{args.output_prefix}_diagnostics.csv"
    predictions_path = metrics_dir / f"{args.output_prefix}_predictions.csv"
    report_path = metrics_dir / f"{args.output_prefix}_report.md"
    slice_summary.to_csv(summary_path, index=False)
    slice_lifts.to_csv(lifts_path, index=False)
    stable.to_csv(stable_path, index=False)
    diagnostics.to_csv(diagnostics_path, index=False)
    predictions.to_csv(predictions_path, index=False)
    write_report(report_path, slice_summary, slice_lifts, stable, diagnostics)
    print(f"wrote {summary_path}")
    print(f"wrote {lifts_path}")
    print(f"wrote {stable_path}")
    print(f"wrote {report_path}")
    print(stable.to_string(index=False))


if __name__ == "__main__":
    main()
