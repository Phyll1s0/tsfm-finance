from __future__ import annotations

import argparse
import os
import sys
from dataclasses import dataclass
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

from tsfm_finance.data.features import build_financial_features, finlite_feature_columns
from tsfm_finance.evaluation.metrics import mae, rmse


RETURN_VOL_FEATURES = [
    "log_return",
    "return_mean_5",
    "return_std_5",
    "realized_vol_5",
    "return_mean_10",
    "return_std_10",
    "realized_vol_10",
    "return_mean_20",
    "return_std_20",
    "realized_vol_20",
    "market_return",
    "market_return_mean_20",
    "market_realized_vol_20",
    "regional_market_return",
    "regional_market_return_mean_20",
    "regional_market_realized_vol_20",
    "theme_market_return",
    "theme_market_return_mean_20",
    "theme_market_realized_vol_20",
    "is_us_equity",
    "is_china_equity",
    "is_crypto",
]


@dataclass(frozen=True)
class ShrinkConfig:
    name: str
    scale: float
    threshold: float
    threshold_quantile: float
    use_zero_fallback: bool
    val_mae: float
    val_directional_accuracy: float
    val_active_fraction: float


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train h1 residual models and calibrate shrinkage/gating against the zero-return baseline."
    )
    parser.add_argument(
        "--data",
        default=str(PROJECT_ROOT / "data" / "processed" / "yfinance_personal_watchlist_daily_ohlcv_latest.csv"),
    )
    parser.add_argument("--horizon", type=int, default=1)
    parser.add_argument("--train-end", default="2021-12-31")
    parser.add_argument("--val-end", default="2023-12-31")
    parser.add_argument("--as-of-date", default=None)
    parser.add_argument("--allow-stale-days", type=int, default=0)
    parser.add_argument("--alphas", nargs="+", type=float, default=[0.01, 0.1, 1.0, 10.0, 100.0, 1000.0])
    parser.add_argument(
        "--scales",
        nargs="+",
        type=float,
        default=[0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.75, 0.9, 1.0],
    )
    parser.add_argument(
        "--gate-quantiles",
        nargs="+",
        type=float,
        default=[0.0, 0.25, 0.5, 0.7, 0.8, 0.9, 0.95],
        help="Quantiles of absolute validation predictions used as confidence gates.",
    )
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--manifest", default=str(PROJECT_ROOT / "configs" / "stock_universes.csv"))
    parser.add_argument("--output-prefix", default="personal_watchlist_next_return_h1_residual_shrinkage")
    return parser.parse_args()


def load_manifest(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame(columns=["symbol", "name", "region", "theme", "baskets"])
    manifest = pd.read_csv(path)
    keep = [col for col in ["symbol", "name", "region", "theme", "baskets"] if col in manifest.columns]
    return manifest[keep].drop_duplicates("symbol")


def fit_ridge(frame: pd.DataFrame, feature_cols: list[str], target_col: str, alpha: float):
    model = make_pipeline(StandardScaler(), Ridge(alpha=alpha))
    model.fit(frame[feature_cols], frame[target_col])
    return model


def choose_alpha(train: pd.DataFrame, val: pd.DataFrame, feature_cols: list[str], target_col: str, alphas: list[float]) -> float:
    best_alpha = alphas[0]
    best_score = float("inf")
    for alpha in alphas:
        model = fit_ridge(train, feature_cols, target_col, alpha)
        pred = model.predict(val[feature_cols])
        score = mae(val[target_col], pred)
        if score < best_score:
            best_alpha = alpha
            best_score = score
    return best_alpha


def directional_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    mask = y_pred != 0
    if not np.any(mask):
        return float("nan")
    return float((np.sign(y_true[mask]) == np.sign(y_pred[mask])).mean())


def apply_gate(raw_pred: np.ndarray, scale: float, threshold: float) -> np.ndarray:
    pred = np.asarray(raw_pred, dtype=float) * scale
    return np.where(np.abs(raw_pred) >= threshold, pred, 0.0)


def calibrate_global(raw_pred: np.ndarray, y_true: np.ndarray, scales: list[float]) -> ShrinkConfig:
    best: ShrinkConfig | None = None
    for scale in scales:
        pred = raw_pred * scale
        score = mae(y_true, pred)
        active_fraction = float((pred != 0).mean())
        config = ShrinkConfig(
            name="global_shrink",
            scale=float(scale),
            threshold=0.0,
            threshold_quantile=0.0,
            use_zero_fallback=False,
            val_mae=float(score),
            val_directional_accuracy=directional_accuracy(y_true, pred),
            val_active_fraction=active_fraction,
        )
        if best is None or (config.val_mae, -config.val_active_fraction, config.scale) < (
            best.val_mae,
            -best.val_active_fraction,
            best.scale,
        ):
            best = config
    if best is None:
        raise ValueError("No global shrink candidate was evaluated.")
    return best


def calibrate_confidence_gate(
    raw_pred: np.ndarray,
    y_true: np.ndarray,
    scales: list[float],
    gate_quantiles: list[float],
) -> ShrinkConfig:
    abs_pred = np.abs(raw_pred)
    best: ShrinkConfig | None = None
    for quantile in gate_quantiles:
        threshold = float(np.quantile(abs_pred, quantile))
        for scale in scales:
            pred = apply_gate(raw_pred, scale=scale, threshold=threshold)
            score = mae(y_true, pred)
            active_fraction = float((pred != 0).mean())
            config = ShrinkConfig(
                name="confidence_gate",
                scale=float(scale),
                threshold=threshold,
                threshold_quantile=float(quantile),
                use_zero_fallback=False,
                val_mae=float(score),
                val_directional_accuracy=directional_accuracy(y_true, pred),
                val_active_fraction=active_fraction,
            )
            candidate_key = (config.val_mae, -config.val_active_fraction, config.threshold_quantile, config.scale)
            if best is None or candidate_key < (best.val_mae, -best.val_active_fraction, best.threshold_quantile, best.scale):
                best = config
    if best is None:
        raise ValueError("No confidence gate candidate was evaluated.")
    return best


def config_to_prediction(raw_pred: np.ndarray, config: ShrinkConfig) -> np.ndarray:
    if config.use_zero_fallback:
        return np.zeros_like(raw_pred, dtype=float)
    if config.name == "raw":
        return raw_pred
    return apply_gate(raw_pred, scale=config.scale, threshold=config.threshold)


def prediction_frame(frame: pd.DataFrame, raw_pred: np.ndarray, pred: np.ndarray, model_name: str, config: ShrinkConfig | None) -> pd.DataFrame:
    out = frame[["symbol", "date", "close"]].copy()
    out["model"] = model_name
    out["true_return"] = frame["target"].to_numpy(dtype=float)
    out["raw_pred_return"] = np.asarray(raw_pred, dtype=float)
    out["pred_return"] = np.asarray(pred, dtype=float)
    out["is_active"] = out["pred_return"] != 0
    out["true_next_close"] = out["close"] * np.exp(out["true_return"])
    out["pred_next_close"] = out["close"] * np.exp(out["pred_return"])
    out["return_abs_error"] = (out["true_return"] - out["pred_return"]).abs()
    out["price_abs_error"] = (out["true_next_close"] - out["pred_next_close"]).abs()
    out["direction_correct"] = np.where(
        out["is_active"],
        np.sign(out["true_return"]) == np.sign(out["pred_return"]),
        np.nan,
    )
    if config is not None:
        out["shrink_scale"] = config.scale
        out["confidence_threshold"] = config.threshold
        out["confidence_quantile"] = config.threshold_quantile
        out["zero_fallback"] = config.use_zero_fallback
    return out


def summarize_predictions(preds: pd.DataFrame, zero_reference: pd.DataFrame) -> pd.DataFrame:
    zero_return_mae = mae(zero_reference["true_return"], zero_reference["pred_return"])
    zero_price_mae = mae(zero_reference["true_next_close"], zero_reference["pred_next_close"])
    rows: list[dict] = []
    for model, group in preds.groupby("model", sort=False):
        active = group[group["is_active"]]
        direction = group["direction_correct"].dropna()
        return_mae = mae(group["true_return"], group["pred_return"])
        price_mae = mae(group["true_next_close"], group["pred_next_close"])
        rows.append(
            {
                "model": model,
                "return_mae": return_mae,
                "return_rmse": rmse(group["true_return"], group["pred_return"]),
                "price_mae": price_mae,
                "directional_accuracy_active": float(direction.mean()) if not direction.empty else float("nan"),
                "active_fraction": float(group["is_active"].mean()),
                "active_sample_count": int(len(active)),
                "sample_count": int(len(group)),
                "active_return_mae": mae(active["true_return"], active["pred_return"]) if not active.empty else float("nan"),
                "avg_true_return": float(group["true_return"].mean()),
                "avg_pred_return": float(group["pred_return"].mean()),
                "relative_return_mae_vs_zero": return_mae / zero_return_mae if zero_return_mae else float("nan"),
                "relative_price_mae_vs_zero": price_mae / zero_price_mae if zero_price_mae else float("nan"),
                "shrink_scale": float(group["shrink_scale"].iloc[0]) if "shrink_scale" in group.columns else float("nan"),
                "confidence_threshold": float(group["confidence_threshold"].iloc[0]) if "confidence_threshold" in group.columns else float("nan"),
                "confidence_quantile": float(group["confidence_quantile"].iloc[0]) if "confidence_quantile" in group.columns else float("nan"),
                "zero_fallback": bool(group["zero_fallback"].iloc[0]) if "zero_fallback" in group.columns else False,
            }
        )
    return pd.DataFrame(rows).sort_values("return_mae").reset_index(drop=True)


def safe_markdown_table(frame: pd.DataFrame) -> str:
    columns = list(frame.columns)
    lines = [
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join(["---"] * len(columns)) + " |",
    ]
    for _, row in frame.iterrows():
        values: list[str] = []
        for column in columns:
            value = row[column]
            if isinstance(value, float):
                values.append("" if np.isnan(value) else f"{value:.6g}")
            else:
                values.append(str(value))
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines)


def select_latest_rows(features: pd.DataFrame, feature_cols: list[str], as_of: pd.Timestamp, allow_stale_days: int) -> pd.DataFrame:
    min_date = as_of - pd.Timedelta(days=allow_stale_days)
    rows: list[pd.Series] = []
    for _, symbol_frame in features.groupby("symbol", sort=False):
        usable = symbol_frame[symbol_frame["date"] <= as_of].sort_values("date")
        if usable.empty:
            continue
        latest = usable.iloc[-1]
        if pd.Timestamp(latest["date"]) < min_date:
            continue
        if latest[feature_cols].isna().any():
            continue
        rows.append(latest)
    if not rows:
        raise ValueError("No latest rows available for residual shrinkage scoring.")
    return pd.DataFrame(rows).reset_index(drop=True)


def add_latest_scores(
    latest: pd.DataFrame,
    raw_pred: np.ndarray,
    pred: np.ndarray,
    model_name: str,
    config: ShrinkConfig,
    manifest: pd.DataFrame,
) -> pd.DataFrame:
    scored = latest[["symbol", "date", "close", "volume"]].copy()
    scored = scored.rename(columns={"date": "as_of_date", "close": "current_close"})
    scored["as_of_date"] = pd.to_datetime(scored["as_of_date"]).dt.date.astype(str)
    scored["model"] = model_name
    scored["raw_pred_return_1"] = np.asarray(raw_pred, dtype=float)
    scored["pred_return_1"] = np.asarray(pred, dtype=float)
    scored["is_active"] = scored["pred_return_1"] != 0
    scored["pred_pct_change_1"] = np.expm1(scored["pred_return_1"])
    scored["pred_next_close"] = scored["current_close"] * np.exp(scored["pred_return_1"])
    scored["confidence_abs_raw_pred"] = np.abs(scored["raw_pred_return_1"])
    scored["confidence_threshold"] = config.threshold
    scored["shrink_scale"] = config.scale
    scored["rank_by_pred_return"] = scored["pred_return_1"].rank(ascending=False, method="min").astype(int)
    scored = scored.sort_values(["rank_by_pred_return", "symbol"]).reset_index(drop=True)
    if not manifest.empty:
        scored = scored.merge(manifest, on="symbol", how="left")
        front = [
            col
            for col in [
                "rank_by_pred_return",
                "symbol",
                "name",
                "theme",
                "as_of_date",
                "current_close",
                "pred_next_close",
                "pred_pct_change_1",
                "is_active",
            ]
            if col in scored.columns
        ]
        scored = scored[front + [col for col in scored.columns if col not in front]]
    return scored


def main() -> None:
    args = parse_args()
    if args.horizon != 1:
        raise SystemExit("Residual shrinkage branch is intentionally for h1.")

    raw = pd.read_csv(args.data)
    raw["date"] = pd.to_datetime(raw["date"])
    for column in ["open", "high", "low", "close", "volume"]:
        raw[column] = pd.to_numeric(raw[column], errors="coerce")
    raw = raw.dropna(subset=["open", "high", "low", "close"]).copy()
    as_of = pd.Timestamp(args.as_of_date) if args.as_of_date else pd.Timestamp(raw["date"].max())
    raw = raw[raw["date"] <= as_of].copy()

    features = build_financial_features(
        raw,
        horizons=[1],
        market_symbols=sorted(raw["symbol"].unique()),
        train_end=args.train_end,
        val_end=args.val_end,
    )
    target_col = "target_return_1"
    feature_sets = {
        "return_vol_ridge": [col for col in RETURN_VOL_FEATURES if col in features.columns],
        "kline_v2_ridge": [col for col in finlite_feature_columns() if col in features.columns],
    }
    all_feature_cols = sorted(set().union(*feature_sets.values()))
    data = features.dropna(subset=all_feature_cols + [target_col]).copy()
    data = data.rename(columns={target_col: "target"})
    train = data[data["split"] == "train"].copy()
    val = data[data["split"] == "val"].copy()
    train_val = data[data["split"].isin(["train", "val"])].copy()
    test = data[data["split"] == "test"].copy()
    if train.empty or val.empty or test.empty:
        raise SystemExit("Expected non-empty train, val, and test splits.")

    zero_val_mae = mae(val["target"], np.zeros(len(val), dtype=float))
    zero_test = prediction_frame(
        test,
        raw_pred=np.zeros(len(test), dtype=float),
        pred=np.zeros(len(test), dtype=float),
        model_name="zero_return",
        config=ShrinkConfig("zero", 0.0, 0.0, 0.0, True, zero_val_mae, float("nan"), 0.0),
    )
    model_preds: list[pd.DataFrame] = [zero_test]
    calibration_rows: list[dict] = []
    fitted_models: dict[str, tuple[object, list[str], ShrinkConfig]] = {}
    latest_candidates: dict[str, tuple[object, list[str], ShrinkConfig]] = {}

    for base_name, feature_cols in feature_sets.items():
        fit_train = train.dropna(subset=feature_cols + ["target"])
        fit_val = val.dropna(subset=feature_cols + ["target"])
        fit_train_val = train_val.dropna(subset=feature_cols + ["target"])
        fit_test = test.dropna(subset=feature_cols + ["target"])
        if fit_train.empty or fit_val.empty or fit_train_val.empty or fit_test.empty:
            continue

        alpha = choose_alpha(fit_train, fit_val, feature_cols, "target", args.alphas)
        val_model = fit_ridge(fit_train, feature_cols, "target", alpha)
        val_raw = val_model.predict(fit_val[feature_cols])
        final_model = fit_ridge(fit_train_val, feature_cols, "target", alpha)
        test_raw = final_model.predict(fit_test[feature_cols])

        raw_config = ShrinkConfig("raw", 1.0, 0.0, 0.0, False, mae(fit_val["target"], val_raw), directional_accuracy(fit_val["target"].to_numpy(), val_raw), 1.0)
        global_config = calibrate_global(val_raw, fit_val["target"].to_numpy(dtype=float), args.scales)
        gate_config = calibrate_confidence_gate(val_raw, fit_val["target"].to_numpy(dtype=float), args.scales, args.gate_quantiles)
        zero_fallback_config = gate_config
        if gate_config.val_mae >= zero_val_mae:
            zero_fallback_config = ShrinkConfig(
                name="validated_gate_or_zero",
                scale=0.0,
                threshold=gate_config.threshold,
                threshold_quantile=gate_config.threshold_quantile,
                use_zero_fallback=True,
                val_mae=zero_val_mae,
                val_directional_accuracy=float("nan"),
                val_active_fraction=0.0,
            )
        else:
            zero_fallback_config = ShrinkConfig(
                name="validated_gate_or_zero",
                scale=gate_config.scale,
                threshold=gate_config.threshold,
                threshold_quantile=gate_config.threshold_quantile,
                use_zero_fallback=False,
                val_mae=gate_config.val_mae,
                val_directional_accuracy=gate_config.val_directional_accuracy,
                val_active_fraction=gate_config.val_active_fraction,
            )

        configs = {
            f"{base_name}_raw_residual_h1": raw_config,
            f"{base_name}_global_shrink_h1": global_config,
            f"{base_name}_confidence_gate_h1": gate_config,
            f"{base_name}_validated_gate_or_zero_h1": zero_fallback_config,
        }
        for model_name, config in configs.items():
            test_pred = config_to_prediction(test_raw, config)
            model_preds.append(prediction_frame(fit_test, test_raw, test_pred, model_name, config))
            if model_name.endswith("validated_gate_or_zero_h1"):
                latest_candidates[model_name] = (final_model, feature_cols, config)
            calibration_rows.append(
                {
                    "base_model": base_name,
                    "model": model_name,
                    "alpha": alpha,
                    "feature_count": len(feature_cols),
                    "zero_val_mae": zero_val_mae,
                    "val_mae": config.val_mae,
                    "val_mae_improvement_vs_zero_pct": (zero_val_mae - config.val_mae) / zero_val_mae * 100 if zero_val_mae else float("nan"),
                    "val_directional_accuracy_active": config.val_directional_accuracy,
                    "val_active_fraction": config.val_active_fraction,
                    "shrink_scale": config.scale,
                    "confidence_threshold": config.threshold,
                    "confidence_quantile": config.threshold_quantile,
                    "zero_fallback": config.use_zero_fallback,
                }
            )
        fitted_models[base_name] = (final_model, feature_cols, zero_fallback_config)

    predictions = pd.concat(model_preds, ignore_index=True)
    summary = summarize_predictions(predictions, zero_test)
    calibration = pd.DataFrame(calibration_rows).sort_values("val_mae").reset_index(drop=True)

    metrics_dir = PROJECT_ROOT / "results" / "metrics"
    scores_dir = PROJECT_ROOT / "results" / "scores"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    scores_dir.mkdir(parents=True, exist_ok=True)
    prefix = args.output_prefix
    summary_path = metrics_dir / f"{prefix}_summary.csv"
    predictions_path = metrics_dir / f"{prefix}_test_predictions.csv"
    calibration_path = metrics_dir / f"{prefix}_calibration.csv"
    report_path = metrics_dir / f"{prefix}_report.md"
    summary.to_csv(summary_path, index=False)
    predictions.to_csv(predictions_path, index=False)
    calibration.to_csv(calibration_path, index=False)

    if latest_candidates:
        selected_latest_name = calibration[
            calibration["model"].isin(latest_candidates.keys())
        ].sort_values("val_mae").iloc[0]["model"]
        latest_model, latest_feature_cols, latest_config = latest_candidates[str(selected_latest_name)]
    else:
        selected_base = "kline_v2_ridge" if "kline_v2_ridge" in fitted_models else next(iter(fitted_models))
        latest_model, latest_feature_cols, latest_config = fitted_models[selected_base]
        selected_latest_name = f"{selected_base}_{latest_config.name}_h1"
    latest = select_latest_rows(features, latest_feature_cols, as_of, args.allow_stale_days)
    latest_raw = latest_model.predict(latest[latest_feature_cols])
    latest_pred = config_to_prediction(latest_raw, latest_config)
    manifest = load_manifest(Path(args.manifest))
    latest_scores = add_latest_scores(latest, latest_raw, latest_pred, str(selected_latest_name), latest_config, manifest)
    score_path = scores_dir / f"{prefix}_{as_of.date().isoformat()}_scores.csv"
    latest_scores.to_csv(score_path, index=False)

    summary_cols = [
        "model",
        "return_mae",
        "relative_return_mae_vs_zero",
        "directional_accuracy_active",
        "active_fraction",
        "shrink_scale",
        "confidence_quantile",
        "zero_fallback",
    ]
    calibration_cols = [
        "model",
        "zero_val_mae",
        "val_mae",
        "val_mae_improvement_vs_zero_pct",
        "val_active_fraction",
        "shrink_scale",
        "confidence_quantile",
        "zero_fallback",
    ]
    top_cols = [
        col
        for col in [
            "rank_by_pred_return",
            "symbol",
            "name",
            "theme",
            "as_of_date",
            "current_close",
            "pred_next_close",
            "pred_pct_change_1",
            "is_active",
            "raw_pred_return_1",
        ]
        if col in latest_scores.columns
    ]
    latest_active = latest_scores[latest_scores["is_active"]].sort_values("pred_pct_change_1", ascending=True)
    latest_positive = latest_scores[(latest_scores["is_active"]) & (latest_scores["pred_pct_change_1"] > 0)].sort_values(
        "pred_pct_change_1",
        ascending=False,
    )
    latest_raw_positive = latest_scores.sort_values("raw_pred_return_1", ascending=False)
    active_section = (
        safe_markdown_table(latest_active.head(args.top_k)[top_cols])
        if not latest_active.empty
        else "No active high-confidence signals on this as-of date."
    )
    positive_section = (
        safe_markdown_table(latest_positive.head(args.top_k)[top_cols])
        if not latest_positive.empty
        else "No active high-confidence positive signals on this as-of date."
    )
    report_lines = [
        "# H1 Residual Shrinkage",
        "",
        f"data: `{args.data}`",
        f"as_of_date: `{as_of.date().isoformat()}`",
        "baseline: `zero_return`",
        "residual target: `target_return_1 - 0`",
        "calibration: train-only model creates val predictions; val selects shrink scale and confidence gate; final model is refit on train+val.",
        "",
        "## Calibration",
        "",
        safe_markdown_table(calibration[calibration_cols]),
        "",
        "## Test Summary",
        "",
        safe_markdown_table(summary[summary_cols]),
        "",
        "## Latest Active Positive Signals",
        "",
        positive_section,
        "",
        "## Latest Active Signals",
        "",
        active_section,
        "",
        "## Latest Raw Positive Signals Below/Above Gate",
        "",
        safe_markdown_table(latest_raw_positive.head(args.top_k)[top_cols]),
        "",
        "Interpretation: research output only, not investment advice.",
    ]
    report_path.write_text("\n".join(report_lines) + "\n", encoding="utf-8")

    print("Calibration:")
    print(calibration[calibration_cols].to_string(index=False))
    print("\nTest summary:")
    print(summary[summary_cols].to_string(index=False))
    print("\nLatest top scores:")
    if latest_positive.empty:
        print("No active high-confidence positive signals on this as-of date.")
    else:
        print(latest_positive.head(args.top_k)[top_cols].to_string(index=False))
    print("\nLatest active signals:")
    print(active_section)
    print(f"\nSaved summary: {summary_path}")
    print(f"Saved predictions: {predictions_path}")
    print(f"Saved calibration: {calibration_path}")
    print(f"Saved latest scores: {score_path}")
    print(f"Saved report: {report_path}")


if __name__ == "__main__":
    main()
