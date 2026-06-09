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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="P56.4c Ridge-base volatility residual/calibration audit."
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
    parser.add_argument("--stack-alphas", type=float, nargs="+", default=[0.0, 0.01, 0.1, 1.0, 10.0])
    parser.add_argument("--min-assets-per-date", type=int, default=20)
    parser.add_argument("--output-prefix", default="p56c_volatility_residual_calibration")
    return parser.parse_args()


def safe_float(value: object) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return float("nan")
    return out if np.isfinite(out) else float("nan")


def r2_score_np(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    valid = np.isfinite(y_true) & np.isfinite(y_pred)
    if valid.sum() < 2:
        return float("nan")
    true = y_true[valid]
    pred = y_pred[valid]
    denom = float(np.sum((true - true.mean()) ** 2))
    if denom <= 0:
        return float("nan")
    return float(1.0 - np.sum((true - pred) ** 2) / denom)


def spearman_np(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    frame = pd.DataFrame({"true": y_true, "pred": y_pred}).replace([np.inf, -np.inf], np.nan).dropna()
    if len(frame) < 2 or frame["true"].nunique() < 2 or frame["pred"].nunique() < 2:
        return float("nan")
    return safe_float(frame["true"].rank(method="average").corr(frame["pred"].rank(method="average")))


def mae_np(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    valid = np.isfinite(y_true) & np.isfinite(y_pred)
    return float(np.mean(np.abs(y_true[valid] - y_pred[valid]))) if valid.any() else float("nan")


def clean_features(features: pd.DataFrame, feature_cols: list[str], target_col: str) -> pd.DataFrame:
    return features.replace([np.inf, -np.inf], np.nan).dropna(subset=feature_cols + [target_col]).copy()


def choose_ridge_alpha(
    train: pd.DataFrame,
    val: pd.DataFrame,
    feature_cols: list[str],
    target_col: str,
    alphas: list[float],
) -> tuple[float, float, object]:
    best_alpha = float(alphas[0])
    best_mae = float("inf")
    best_model = None
    for alpha in alphas:
        model = make_pipeline(StandardScaler(), Ridge(alpha=float(alpha)))
        model.fit(train[feature_cols], train[target_col])
        pred = model.predict(val[feature_cols])
        current_mae = mae_np(val[target_col].to_numpy(dtype=float), pred)
        if current_mae < best_mae:
            best_mae = current_mae
            best_alpha = float(alpha)
            best_model = model
    if best_model is None:
        raise ValueError("could not fit ridge model")
    return best_alpha, best_mae, best_model


def load_transformer(path: Path, horizon: int, split: str) -> pd.DataFrame:
    frame = pd.read_csv(path)
    required = {"split", "symbol", "origin_date", "horizon", "pred_volatility"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"transformer directions missing columns: {sorted(missing)}")
    frame = frame[(frame["split"].astype(str) == split) & (frame["horizon"].astype(int) == int(horizon))].copy()
    frame["symbol"] = frame["symbol"].astype(str)
    frame["origin_date"] = pd.to_datetime(frame["origin_date"]).dt.strftime("%Y-%m-%d")
    frame["pred_transformer_vol"] = pd.to_numeric(frame["pred_volatility"], errors="coerce")
    return frame[["symbol", "origin_date", "horizon", "pred_transformer_vol"]]


def build_eval_frame(
    features: pd.DataFrame,
    transformer_path: Path,
    split: str,
    horizon: int,
    min_assets_per_date: int,
) -> pd.DataFrame:
    target_col = f"target_realized_vol_{horizon}"
    data = features[features["split"].astype(str) == split].copy()
    data["symbol"] = data["symbol"].astype(str)
    data["origin_date"] = pd.to_datetime(data["date"]).dt.strftime("%Y-%m-%d")
    data["true_volatility"] = pd.to_numeric(data[target_col], errors="coerce")
    if "realized_vol_20" in data.columns:
        data["pred_rolling20_scaled"] = pd.to_numeric(data["realized_vol_20"], errors="coerce") * np.sqrt(float(horizon) / 20.0)
    else:
        data["pred_rolling20_scaled"] = np.nan
    transformer = load_transformer(transformer_path, horizon, split)
    data = data.merge(transformer, on=["symbol", "origin_date"], how="inner")
    data = data.replace([np.inf, -np.inf], np.nan).dropna(subset=["true_volatility", "pred_transformer_vol"])
    counts = data.groupby("origin_date")["symbol"].transform("count")
    return data[counts >= int(min_assets_per_date)].copy()


def metric_row(
    frame: pd.DataFrame,
    split: str,
    model: str,
    horizon: int,
    pred_col: str,
    val_mae: float,
    note: str,
) -> dict[str, object]:
    data = frame[["origin_date", "symbol", "true_volatility", pred_col]].replace([np.inf, -np.inf], np.nan).dropna()
    y_true = data["true_volatility"].to_numpy(dtype=float)
    y_pred = data[pred_col].to_numpy(dtype=float)
    by_date_rows: list[dict[str, object]] = []
    for origin_date, group in data.groupby("origin_date", sort=False):
        if len(group) < 2:
            continue
        by_date_rows.append(
            {
                "origin_date": origin_date,
                "date_mae": mae_np(
                    group["true_volatility"].to_numpy(dtype=float),
                    group[pred_col].to_numpy(dtype=float),
                ),
                "date_spearman": spearman_np(
                    group["true_volatility"].to_numpy(dtype=float),
                    group[pred_col].to_numpy(dtype=float),
                ),
                "asset_count": int(len(group)),
            }
        )
    by_date = pd.DataFrame(by_date_rows)
    return {
        "split": split,
        "model": model,
        "horizon": int(horizon),
        "val_mae_for_selection": val_mae,
        "mae": mae_np(y_true, y_pred),
        "rmse": float(np.sqrt(np.mean((y_true - y_pred) ** 2))) if len(data) else float("nan"),
        "r2": r2_score_np(y_true, y_pred),
        "spearman": spearman_np(y_true, y_pred),
        "date_mean_mae": float(by_date["date_mae"].mean()) if not by_date.empty else float("nan"),
        "date_mean_spearman": float(by_date["date_spearman"].mean()) if not by_date.empty else float("nan"),
        "sample_count": int(len(data)),
        "date_count": int(by_date["origin_date"].nunique()) if not by_date.empty else 0,
        "mean_asset_count": float(by_date["asset_count"].mean()) if not by_date.empty else float("nan"),
        "note": note,
    }


def choose_bias(y: np.ndarray, base: np.ndarray) -> tuple[float, float]:
    bias = float(np.nanmedian(y - base))
    return bias, mae_np(y, np.clip(base + bias, a_min=0.0, a_max=None))


def choose_scale_bias(y: np.ndarray, base: np.ndarray) -> tuple[float, float, float]:
    best_scale = 1.0
    best_bias = 0.0
    best_mae = float("inf")
    for scale in np.linspace(0.70, 1.30, 61):
        bias = float(np.nanmedian(y - scale * base))
        pred = np.clip(scale * base + bias, a_min=0.0, a_max=None)
        current_mae = mae_np(y, pred)
        if current_mae < best_mae:
            best_scale = float(scale)
            best_bias = bias
            best_mae = current_mae
    return best_scale, best_bias, best_mae


def choose_blend(y: np.ndarray, base: np.ndarray, transformer: np.ndarray) -> tuple[float, float]:
    best_weight = 0.0
    best_mae = float("inf")
    for weight in np.linspace(-0.50, 1.50, 81):
        pred = np.clip((1.0 - weight) * base + weight * transformer, a_min=0.0, a_max=None)
        current_mae = mae_np(y, pred)
        if current_mae < best_mae:
            best_weight = float(weight)
            best_mae = current_mae
    return best_weight, best_mae


def fit_stack(
    val: pd.DataFrame,
    test: pd.DataFrame,
    stack_alphas: list[float],
) -> tuple[np.ndarray, float, float]:
    feature_cols = [
        "pred_ridge_valbase",
        "pred_transformer_vol",
        "pred_rolling20_scaled",
        "ridge_minus_transformer",
    ]
    train = val.replace([np.inf, -np.inf], np.nan).dropna(subset=feature_cols + ["true_volatility"]).copy()
    eval_frame = test.replace([np.inf, -np.inf], np.nan).dropna(subset=feature_cols + ["true_volatility"]).copy()
    if train.empty or eval_frame.empty:
        return np.full(len(test), np.nan), float("nan"), float("nan")
    best_alpha = float(stack_alphas[0])
    best_val_mae = float("inf")
    best_model = None
    for alpha in stack_alphas:
        model = make_pipeline(StandardScaler(), Ridge(alpha=float(alpha)))
        model.fit(train[feature_cols], train["true_volatility"])
        val_pred = np.clip(model.predict(train[feature_cols]), a_min=0.0, a_max=None)
        current_mae = mae_np(train["true_volatility"].to_numpy(dtype=float), val_pred)
        if current_mae < best_val_mae:
            best_alpha = float(alpha)
            best_val_mae = current_mae
            best_model = model
    pred_series = pd.Series(np.nan, index=test.index, dtype=float)
    if best_model is not None:
        pred_series.loc[eval_frame.index] = np.clip(best_model.predict(eval_frame[feature_cols]), a_min=0.0, a_max=None)
    return pred_series.to_numpy(dtype=float), best_alpha, best_val_mae


def add_calibrated_predictions(
    val: pd.DataFrame,
    test: pd.DataFrame,
    stack_alphas: list[float],
) -> tuple[pd.DataFrame, pd.DataFrame, list[dict[str, object]]]:
    y_val = val["true_volatility"].to_numpy(dtype=float)
    base_val = val["pred_ridge_valbase"].to_numpy(dtype=float)
    transformer_val = val["pred_transformer_vol"].to_numpy(dtype=float)
    diagnostics: list[dict[str, object]] = []

    bias, bias_val_mae = choose_bias(y_val, base_val)
    scale, scale_bias, scale_val_mae = choose_scale_bias(y_val, base_val)
    blend_weight, blend_val_mae = choose_blend(y_val, base_val, transformer_val)

    out_val = val.copy()
    out_test = test.copy()
    out_val["pred_ridge_bias_calibrated"] = np.clip(out_val["pred_ridge_valbase"] + bias, a_min=0.0, a_max=None)
    out_test["pred_ridge_bias_calibrated"] = np.clip(out_test["pred_ridge_final"] + bias, a_min=0.0, a_max=None)
    out_val["pred_ridge_scale_bias_calibrated"] = np.clip(
        scale * out_val["pred_ridge_valbase"] + scale_bias,
        a_min=0.0,
        a_max=None,
    )
    out_test["pred_ridge_scale_bias_calibrated"] = np.clip(
        scale * out_test["pred_ridge_final"] + scale_bias,
        a_min=0.0,
        a_max=None,
    )
    out_val["pred_ridge_transformer_blend"] = np.clip(
        (1.0 - blend_weight) * out_val["pred_ridge_valbase"] + blend_weight * out_val["pred_transformer_vol"],
        a_min=0.0,
        a_max=None,
    )
    out_test["pred_ridge_transformer_blend"] = np.clip(
        (1.0 - blend_weight) * out_test["pred_ridge_final"] + blend_weight * out_test["pred_transformer_vol"],
        a_min=0.0,
        a_max=None,
    )
    out_val["ridge_minus_transformer"] = out_val["pred_ridge_valbase"] - out_val["pred_transformer_vol"]
    out_test["pred_ridge_valbase"] = out_test["pred_ridge_final"]
    out_test["ridge_minus_transformer"] = out_test["pred_ridge_final"] - out_test["pred_transformer_vol"]
    stack_pred, stack_alpha, stack_val_mae = fit_stack(out_val, out_test, stack_alphas)
    out_test["pred_val_linear_stack"] = stack_pred
    stack_val_pred, _, _ = fit_stack(out_val, out_val, [stack_alpha])
    out_val["pred_val_linear_stack"] = stack_val_pred

    diagnostics.extend(
        [
            {"method": "ridge_bias_calibrated", "parameter": "bias", "value": bias, "val_mae": bias_val_mae},
            {
                "method": "ridge_scale_bias_calibrated",
                "parameter": "scale,bias",
                "value": f"{scale:.6f},{scale_bias:.6f}",
                "val_mae": scale_val_mae,
            },
            {
                "method": "ridge_transformer_blend",
                "parameter": "transformer_weight",
                "value": blend_weight,
                "val_mae": blend_val_mae,
            },
            {
                "method": "val_linear_stack",
                "parameter": "stack_alpha",
                "value": stack_alpha,
                "val_mae": stack_val_mae,
            },
        ]
    )
    return out_val, out_test, diagnostics


def write_report(path: Path, summary: pd.DataFrame, diagnostics: pd.DataFrame) -> None:
    test = summary[summary["split"] == "test"].sort_values(["horizon", "mae", "model"])
    lines = [
        "# P56.4c Volatility Residual / Calibration",
        "",
        "This audit keeps Ridge K-line volatility as the base model and uses validation-only calibration to decide how, or whether, Transformer volatility predictions should modify it.",
        "",
        "## Test Summary",
        "",
        "| horizon | model | MAE | RMSE | R2 | Spearman | date MAE | date Spearman | samples | dates | note |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for row in test.to_dict("records"):
        lines.append(
            "| {horizon} | {model} | {mae:.6f} | {rmse:.6f} | {r2:.6f} | {spearman:.6f} | {date_mae:.6f} | {date_spearman:.6f} | {samples} | {dates} | {note} |".format(
                horizon=int(row["horizon"]),
                model=row["model"],
                mae=safe_float(row["mae"]),
                rmse=safe_float(row["rmse"]),
                r2=safe_float(row["r2"]),
                spearman=safe_float(row["spearman"]),
                date_mae=safe_float(row["date_mean_mae"]),
                date_spearman=safe_float(row["date_mean_spearman"]),
                samples=int(row["sample_count"]),
                dates=int(row["date_count"]),
                note=row["note"],
            )
        )
    lines.extend(
        [
            "",
            "## Calibration Choices",
            "",
            "| horizon | method | parameter | value | val MAE |",
            "|---:|---|---|---|---:|",
        ]
    )
    for row in diagnostics.to_dict("records"):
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
            "- If calibration does not beat `ridge_kline_vol_final`, the Transformer residual should not be added to the volatility benchmark.",
            "- If it improves MAE but lowers Spearman sharply, it is a scale calibration only, not a better cross-sectional risk ranker.",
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
    prediction_frames: list[pd.DataFrame] = []
    diagnostics_rows: list[dict[str, object]] = []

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

        candidates = [
            (
                "ridge_kline_vol_final",
                "pred_ridge_final",
                val_ridge_mae,
                "Ridge K-line volatility baseline fit on train+val after alpha selection.",
            ),
            (
                "p56b_dedicated_vol_patch_transformer",
                "pred_transformer_vol",
                mae_np(val["true_volatility"].to_numpy(dtype=float), val["pred_transformer_vol"].to_numpy(dtype=float)),
                "Dedicated volatility-only Patch Transformer.",
            ),
            (
                "ridge_bias_calibrated",
                "pred_ridge_bias_calibrated",
                next(row["val_mae"] for row in cal_diag if row["method"] == "ridge_bias_calibrated"),
                "Validation median residual bias applied to Ridge.",
            ),
            (
                "ridge_scale_bias_calibrated",
                "pred_ridge_scale_bias_calibrated",
                next(row["val_mae"] for row in cal_diag if row["method"] == "ridge_scale_bias_calibrated"),
                "Validation-selected scale plus bias applied to Ridge.",
            ),
            (
                "ridge_transformer_blend",
                "pred_ridge_transformer_blend",
                next(row["val_mae"] for row in cal_diag if row["method"] == "ridge_transformer_blend"),
                "Validation-selected convex/extended blend of Ridge and Transformer.",
            ),
            (
                "val_linear_stack",
                "pred_val_linear_stack",
                next(row["val_mae"] for row in cal_diag if row["method"] == "val_linear_stack"),
                "Ridge stack trained on validation predictions only.",
            ),
        ]
        for model_id, pred_col, val_mae, note in candidates:
            summary_rows.append(metric_row(test, "test", model_id, horizon, pred_col, float(val_mae), note))
        prediction_frames.append(test.assign(horizon=horizon))

    summary = pd.DataFrame(summary_rows)
    diagnostics = pd.DataFrame(diagnostics_rows)
    predictions = pd.concat(prediction_frames, ignore_index=True) if prediction_frames else pd.DataFrame()

    metrics_dir = PROJECT_ROOT / "results" / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    summary_path = metrics_dir / f"{args.output_prefix}_summary.csv"
    diagnostics_path = metrics_dir / f"{args.output_prefix}_diagnostics.csv"
    predictions_path = metrics_dir / f"{args.output_prefix}_predictions.csv"
    report_path = metrics_dir / f"{args.output_prefix}_report.md"
    summary.to_csv(summary_path, index=False)
    diagnostics.to_csv(diagnostics_path, index=False)
    predictions.to_csv(predictions_path, index=False)
    write_report(report_path, summary, diagnostics)
    print(f"wrote {summary_path}")
    print(f"wrote {diagnostics_path}")
    print(f"wrote {report_path}")
    print(summary.sort_values(['horizon', 'mae']).to_string(index=False))


if __name__ == "__main__":
    main()
