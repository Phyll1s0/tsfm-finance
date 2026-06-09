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
        description="P56.4 Kronos-style realized-volatility benchmark for all-A P51 features."
    )
    parser.add_argument(
        "--features",
        default=str(PROJECT_ROOT / "data" / "processed" / "p51_all_a_300_features_h5_h20_h30.csv"),
    )
    parser.add_argument(
        "--p51-directions",
        default=str(PROJECT_ROOT / "results" / "metrics" / "p51_all_a_300_no_ce_cuda_ablation_directions.csv"),
    )
    parser.add_argument("--horizons", type=int, nargs="+", default=[5, 20, 30])
    parser.add_argument("--alphas", type=float, nargs="+", default=[0.1, 1.0, 10.0, 100.0, 300.0])
    parser.add_argument("--output-prefix", default="p56_kronos_style_volatility_benchmark")
    parser.add_argument("--min-assets-per-date", type=int, default=20)
    parser.add_argument("--transformer-model-id", default="p51_patch_transformer_vol_head")
    parser.add_argument(
        "--transformer-note",
        default="P51 no-CE patch Transformer volatility head trained jointly with return objective",
    )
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


def metric_row(frame: pd.DataFrame, model: str, horizon: int, pred_col: str, note: str) -> dict[str, object]:
    data = frame[["origin_date", "symbol", "true_volatility", pred_col]].replace([np.inf, -np.inf], np.nan).dropna()
    if data.empty:
        return {
            "model": model,
            "horizon": int(horizon),
            "sample_count": 0,
            "date_count": 0,
            "mae": float("nan"),
            "rmse": float("nan"),
            "r2": float("nan"),
            "spearman": float("nan"),
            "date_mean_mae": float("nan"),
            "date_mean_spearman": float("nan"),
            "note": note,
        }
    y_true = data["true_volatility"].to_numpy(dtype=float)
    y_pred = data[pred_col].to_numpy(dtype=float)
    by_date_rows: list[dict[str, float]] = []
    for origin_date, group in data.groupby("origin_date", sort=False):
        if len(group) < 2:
            continue
        true = group["true_volatility"].to_numpy(dtype=float)
        pred = group[pred_col].to_numpy(dtype=float)
        by_date_rows.append(
            {
                "origin_date": origin_date,
                "date_mae": float(np.mean(np.abs(true - pred))),
                "date_spearman": spearman_np(true, pred),
                "asset_count": int(len(group)),
            }
        )
    by_date = pd.DataFrame(by_date_rows)
    return {
        "model": model,
        "horizon": int(horizon),
        "sample_count": int(len(data)),
        "date_count": int(by_date["origin_date"].nunique()) if not by_date.empty else 0,
        "mae": float(np.mean(np.abs(y_true - y_pred))),
        "rmse": float(np.sqrt(np.mean((y_true - y_pred) ** 2))),
        "r2": r2_score_np(y_true, y_pred),
        "spearman": spearman_np(y_true, y_pred),
        "date_mean_mae": float(by_date["date_mae"].mean()) if not by_date.empty else float("nan"),
        "date_mean_spearman": float(by_date["date_spearman"].mean()) if not by_date.empty else float("nan"),
        "note": note,
    }


def add_naive_predictions(frame: pd.DataFrame, horizon: int) -> pd.DataFrame:
    out = frame.copy()
    out["pred_constant_train_mean"] = np.nan
    if horizon == 5 and "realized_vol_5" in out.columns:
        out["pred_rolling_same_horizon"] = out["realized_vol_5"]
    elif horizon == 20 and "realized_vol_20" in out.columns:
        out["pred_rolling_same_horizon"] = out["realized_vol_20"]
    else:
        out["pred_rolling_same_horizon"] = out["realized_vol_20"] * np.sqrt(float(horizon) / 20.0)
    out["pred_rolling20_scaled"] = out["realized_vol_20"] * np.sqrt(float(horizon) / 20.0)
    if "market_realized_vol_20" in out.columns:
        out["pred_market_vol20_scaled"] = out["market_realized_vol_20"] * np.sqrt(float(horizon) / 20.0)
    else:
        out["pred_market_vol20_scaled"] = np.nan
    return out


def choose_ridge_alpha(
    train: pd.DataFrame,
    val: pd.DataFrame,
    feature_cols: list[str],
    target_col: str,
    alphas: list[float],
) -> tuple[float, float]:
    best_alpha = float(alphas[0])
    best_mae = float("inf")
    for alpha in alphas:
        model = make_pipeline(StandardScaler(), Ridge(alpha=float(alpha)))
        model.fit(train[feature_cols], train[target_col])
        pred = model.predict(val[feature_cols])
        mae = float(np.mean(np.abs(val[target_col].to_numpy(dtype=float) - pred)))
        if mae < best_mae:
            best_mae = mae
            best_alpha = float(alpha)
    return best_alpha, best_mae


def fit_ridge_prediction(
    features: pd.DataFrame,
    eval_frame: pd.DataFrame,
    feature_cols: list[str],
    target_col: str,
    alphas: list[float],
) -> tuple[np.ndarray, float, float]:
    train = features[features["split"] == "train"].replace([np.inf, -np.inf], np.nan).dropna(
        subset=feature_cols + [target_col]
    )
    val = features[features["split"] == "val"].replace([np.inf, -np.inf], np.nan).dropna(subset=feature_cols + [target_col])
    if train.empty or val.empty:
        return np.full(len(eval_frame), np.nan), float("nan"), float("nan")
    best_alpha, best_val_mae = choose_ridge_alpha(train, val, feature_cols, target_col, alphas)
    train_val = pd.concat([train, val], ignore_index=True)
    model = make_pipeline(StandardScaler(), Ridge(alpha=best_alpha))
    model.fit(train_val[feature_cols], train_val[target_col])
    pred = model.predict(eval_frame[feature_cols])
    return pred, best_alpha, best_val_mae


def load_p51_volatility(path: Path, horizon: int) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame(columns=["symbol", "origin_date", "horizon", "pred_p51_vol_head"])
    frame = pd.read_csv(path)
    required = {"symbol", "origin_date", "horizon", "pred_volatility"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"P51 directions missing columns: {sorted(missing)}")
    frame = frame[(frame["split"] == "test") & (frame["horizon"].astype(int) == int(horizon))].copy()
    frame["symbol"] = frame["symbol"].astype(str)
    frame["origin_date"] = pd.to_datetime(frame["origin_date"]).dt.strftime("%Y-%m-%d")
    frame["pred_p51_vol_head"] = pd.to_numeric(frame["pred_volatility"], errors="coerce")
    return frame[["symbol", "origin_date", "horizon", "pred_p51_vol_head"]]


def build_horizon_frame(
    features: pd.DataFrame,
    p51_path: Path,
    horizon: int,
    min_assets_per_date: int,
) -> pd.DataFrame:
    target_col = f"target_realized_vol_{horizon}"
    required = {
        "symbol",
        "date",
        "split",
        target_col,
        "realized_vol_20",
    }
    missing = required - set(features.columns)
    if missing:
        raise ValueError(f"features missing columns for h{horizon}: {sorted(missing)}")
    test = features[features["split"] == "test"].copy()
    test["symbol"] = test["symbol"].astype(str)
    test["origin_date"] = pd.to_datetime(test["date"]).dt.strftime("%Y-%m-%d")
    test["true_volatility"] = pd.to_numeric(test[target_col], errors="coerce")
    p51 = load_p51_volatility(p51_path, horizon)
    if not p51.empty:
        test = test.merge(p51, on=["symbol", "origin_date"], how="inner")
    test = test.replace([np.inf, -np.inf], np.nan).dropna(subset=["true_volatility", "realized_vol_20"])
    counts = test.groupby("origin_date")["symbol"].transform("count")
    test = test[counts >= int(min_assets_per_date)].copy()
    return add_naive_predictions(test, horizon)


def write_report(path: Path, summary: pd.DataFrame, diagnostics: pd.DataFrame, args: argparse.Namespace) -> None:
    ordered = summary.sort_values(["horizon", "mae", "model"], ascending=[True, True, True])
    lines = [
        "# P56.4 Kronos-style Realized Volatility Benchmark",
        "",
        "This benchmark evaluates future realized volatility on the all-A 300 P51 test samples.",
        "",
        "Fairness notes:",
        "- Target is daily close-return realized volatility: sqrt(sum of future log-return squared) for h5/h20/h30.",
        "- P51 rows are joined by symbol/origin_date/horizon from the P51 no-CE directions file, so all listed models are evaluated on the same P51 test sample per horizon.",
        "- P53 is not included yet because the current cached token adapter predicts returns/directions only and has no volatility head.",
        "",
        "## Summary",
        "",
        "| horizon | model | MAE | RMSE | R2 | Spearman | date MAE | date Spearman | samples | dates | note |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for row in ordered.to_dict("records"):
        lines.append(
            "| {horizon} | {model} | {mae:.6f} | {rmse:.6f} | {r2:.6f} | {spearman:.6f} | {date_mean_mae:.6f} | {date_mean_spearman:.6f} | {sample_count} | {date_count} | {note} |".format(
                horizon=int(row["horizon"]),
                model=row["model"],
                mae=safe_float(row["mae"]),
                rmse=safe_float(row["rmse"]),
                r2=safe_float(row["r2"]),
                spearman=safe_float(row["spearman"]),
                date_mean_mae=safe_float(row["date_mean_mae"]),
                date_mean_spearman=safe_float(row["date_mean_spearman"]),
                sample_count=int(row["sample_count"]),
                date_count=int(row["date_count"]),
                note=str(row["note"]),
            )
        )
    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "- This is a first Kronos-style volatility task, not a full high-frequency realized-vol replication.",
            "- A model is useful here only if it improves MAE/R2 against rolling-vol naive baselines; return RankIC alone is not enough.",
            "- If P51 volatility head is weaker than Ridge/naive, the next upgrade should train a dedicated volatility objective instead of reusing the return-optimized checkpoint.",
            "",
            "## Ridge Diagnostics",
            "",
            "| horizon | best alpha | val MAE | feature count |",
            "|---:|---:|---:|---:|",
        ]
    )
    for row in diagnostics.to_dict("records"):
        lines.append(
            "| {horizon} | {best_alpha:.6f} | {val_mae:.6f} | {feature_count} |".format(
                horizon=int(row["horizon"]),
                best_alpha=safe_float(row["best_alpha"]),
                val_mae=safe_float(row["val_mae"]),
                feature_count=int(row["feature_count"]),
            )
        )
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    feature_path = Path(args.features)
    p51_path = Path(args.p51_directions)
    metrics_dir = PROJECT_ROOT / "results" / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)

    features = pd.read_csv(feature_path)
    features["symbol"] = features["symbol"].astype(str)
    features["date"] = pd.to_datetime(features["date"], errors="coerce")
    feature_cols = [col for col in finlite_feature_columns() if col in features.columns]
    if not feature_cols:
        raise ValueError("no FinLite feature columns found")

    summary_rows: list[dict[str, object]] = []
    prediction_frames: list[pd.DataFrame] = []
    diagnostic_rows: list[dict[str, object]] = []

    for horizon in args.horizons:
        target_col = f"target_realized_vol_{int(horizon)}"
        if target_col not in features.columns:
            print(f"skip h{horizon}: missing {target_col}")
            continue
        eval_frame = build_horizon_frame(features, p51_path, int(horizon), args.min_assets_per_date)
        if eval_frame.empty:
            print(f"skip h{horizon}: no aligned test samples")
            continue
        eval_frame = eval_frame.replace([np.inf, -np.inf], np.nan).dropna(subset=feature_cols + ["true_volatility"])
        train_mean = features[features["split"] == "train"][target_col].replace([np.inf, -np.inf], np.nan).dropna().mean()
        eval_frame["pred_constant_train_mean"] = float(train_mean)
        ridge_pred, best_alpha, val_mae = fit_ridge_prediction(
            features,
            eval_frame,
            feature_cols,
            target_col,
            [float(alpha) for alpha in args.alphas],
        )
        eval_frame["pred_ridge_kline_vol"] = np.clip(ridge_pred, a_min=0.0, a_max=None)
        diagnostic_rows.append(
            {
                "horizon": int(horizon),
                "best_alpha": best_alpha,
                "val_mae": val_mae,
                "feature_count": int(len(feature_cols)),
            }
        )
        candidates = [
            ("constant_train_mean", "pred_constant_train_mean", "constant mean of train target volatility"),
            ("rolling_same_horizon", "pred_rolling_same_horizon", "past same-horizon realized volatility; h30 uses scaled vol20"),
            ("rolling20_scaled", "pred_rolling20_scaled", "past 20-day realized volatility scaled by sqrt(h/20)"),
            ("market_vol20_scaled", "pred_market_vol20_scaled", "market realized volatility scaled by sqrt(h/20)"),
            ("ridge_kline_vol", "pred_ridge_kline_vol", "Ridge on FinLite K-line features, alpha selected by val MAE"),
        ]
        if "pred_p51_vol_head" in eval_frame.columns:
            candidates.append((args.transformer_model_id, "pred_p51_vol_head", args.transformer_note))
        for model, pred_col, note in candidates:
            summary_rows.append(metric_row(eval_frame, model, int(horizon), pred_col, note))
        prediction_frames.append(eval_frame.assign(horizon=int(horizon)))

    summary = pd.DataFrame(summary_rows)
    diagnostics = pd.DataFrame(diagnostic_rows)
    predictions = pd.concat(prediction_frames, ignore_index=True) if prediction_frames else pd.DataFrame()

    summary_path = metrics_dir / f"{args.output_prefix}_summary.csv"
    diagnostics_path = metrics_dir / f"{args.output_prefix}_ridge_diagnostics.csv"
    predictions_path = metrics_dir / f"{args.output_prefix}_predictions.csv"
    report_path = metrics_dir / f"{args.output_prefix}_report.md"
    summary.to_csv(summary_path, index=False)
    diagnostics.to_csv(diagnostics_path, index=False)
    predictions.to_csv(predictions_path, index=False)
    write_report(report_path, summary, diagnostics, args)
    print(f"wrote {summary_path}")
    print(f"wrote {report_path}")


if __name__ == "__main__":
    main()
