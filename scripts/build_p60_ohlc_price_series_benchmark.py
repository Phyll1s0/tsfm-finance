from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from tsfm_finance.data.features import finlite_feature_columns


METRICS = PROJECT_ROOT / "results" / "metrics"
CHANNELS = ("open", "high", "low", "close")
PATCHTST_ENSEMBLES = {
    "patchtst_tiny_rank_ensemble": "p60_patchtst_tiny_robust_all_a_300_h5_h20_h30_ctx60_p15s15_dm16_l1",
    "patchtst_dm32_rank_ensemble": "p60_patchtst_capacity_dm32_l1_rank0_e1_all_a_300_h5_h20_h30_ctx60_p15s15",
    "patchtst_date_rank_finetune_rank_ensemble": "p60_patchtst_date_rank_finetune_from_random_all_a_300_h5_h20_h30_ctx60_p15s15_dm16_l1_rw0003_lr2e4",
}
LOCKED_RETURN_SELECTOR = {
    5: "patchtst_date_rank_finetune_rank_ensemble",
    20: "patchtst_dm32_rank_ensemble",
    30: "patchtst_date_rank_finetune_rank_ensemble",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="P60.4 OHLC price-series benchmark for all-A 300.")
    parser.add_argument(
        "--features",
        type=Path,
        default=PROJECT_ROOT / "data" / "processed" / "p51_all_a_300_features_h5_h20_h30.csv",
    )
    parser.add_argument("--metrics-dir", type=Path, default=METRICS)
    parser.add_argument("--horizons", type=int, nargs="+", default=[5, 20, 30])
    parser.add_argument("--seeds", type=int, nargs="+", default=[7, 42, 2026])
    parser.add_argument("--alphas", type=float, nargs="+", default=[0.1, 1.0, 10.0, 100.0, 300.0])
    parser.add_argument("--min-assets-per-date", type=int, default=20)
    parser.add_argument("--output-prefix", default="p60_ohlc_price_series_benchmark")
    return parser.parse_args()


def safe_log_ratio(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
    numerator = pd.to_numeric(numerator, errors="coerce")
    denominator = pd.to_numeric(denominator, errors="coerce")
    ratio = numerator / denominator
    ratio = ratio.where((numerator > 0) & (denominator > 0) & np.isfinite(ratio))
    return np.log(ratio)


def safe_float(value: object) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return float("nan")
    return out if np.isfinite(out) else float("nan")


def pearson_np(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    frame = pd.DataFrame({"true": y_true, "pred": y_pred}).replace([np.inf, -np.inf], np.nan).dropna()
    if len(frame) < 2 or frame["true"].nunique() < 2 or frame["pred"].nunique() < 2:
        return float("nan")
    return safe_float(frame["true"].corr(frame["pred"]))


def spearman_np(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    frame = pd.DataFrame({"true": y_true, "pred": y_pred}).replace([np.inf, -np.inf], np.nan).dropna()
    if len(frame) < 2 or frame["true"].nunique() < 2 or frame["pred"].nunique() < 2:
        return float("nan")
    return safe_float(frame["true"].rank(method="average").corr(frame["pred"].rank(method="average")))


def fit_affine(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    valid = np.isfinite(x) & np.isfinite(y)
    x = x[valid].astype(float)
    y = y[valid].astype(float)
    if len(x) < 3 or float(np.std(x)) == 0.0:
        return float(np.nanmean(y)) if len(y) else 0.0, 0.0
    slope, intercept = np.polyfit(x, y, deg=1)
    return float(intercept), float(slope)


def markdown_table(frame: pd.DataFrame, columns: list[str], max_rows: int | None = None) -> str:
    if frame.empty:
        return "(empty)"
    view = frame[columns].head(max_rows) if max_rows else frame[columns]
    lines = ["|" + "|".join(columns) + "|", "|" + "|".join(["---"] * len(columns)) + "|"]
    for _, row in view.iterrows():
        values = []
        for col in columns:
            value = row[col]
            if isinstance(value, (float, np.floating)):
                values.append(f"{float(value):.6f}" if np.isfinite(value) else "nan")
            else:
                values.append(str(value))
        lines.append("|" + "|".join(values) + "|")
    return "\n".join(lines)


def load_features(path: Path, horizons: list[int]) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(path)
    feature_cols = [col for col in finlite_feature_columns()]
    needed = {
        "symbol",
        "date",
        "split",
        "open",
        "high",
        "low",
        "close",
        "log_close",
        "log_return",
        "log_open_to_prev_close",
        "log_high_to_prev_close",
        "log_low_to_prev_close",
        "return_mean_20",
        *feature_cols,
    }
    frame = pd.read_csv(path, usecols=lambda col: col in needed)
    frame["symbol"] = frame["symbol"].astype(str)
    frame["date"] = pd.to_datetime(frame["date"], errors="coerce")
    for col in set(CHANNELS) | {"log_close", "log_return", "return_mean_20"}:
        if col in frame.columns:
            frame[col] = pd.to_numeric(frame[col], errors="coerce")
    frame = frame.sort_values(["symbol", "date"]).reset_index(drop=True)

    grouped = frame.groupby("symbol", sort=False)
    for channel, daily_col in {
        "open": "log_open_to_prev_close",
        "high": "log_high_to_prev_close",
        "low": "log_low_to_prev_close",
        "close": "log_return",
    }.items():
        frame[f"daily_{channel}_mean_20"] = grouped[daily_col].transform(lambda x: x.rolling(20, min_periods=5).mean())

    for horizon in horizons:
        frame[f"past_return_{horizon}"] = frame["log_close"] - grouped["log_close"].shift(horizon)
        for channel in CHANNELS:
            future = grouped[channel].shift(-horizon)
            frame[f"target_{channel}_{horizon}"] = safe_log_ratio(future, frame["close"])
    return frame


def make_eval_base(features: pd.DataFrame, horizon: int, min_assets_per_date: int) -> pd.DataFrame:
    target_cols = [f"target_{channel}_{horizon}" for channel in CHANNELS]
    cols = [
        "symbol",
        "date",
        "split",
        "return_mean_20",
        f"past_return_{horizon}",
        *[f"daily_{channel}_mean_20" for channel in CHANNELS],
        *target_cols,
    ]
    out = features[cols].copy()
    out["origin_date"] = out["date"].dt.strftime("%Y-%m-%d")
    out = out.replace([np.inf, -np.inf], np.nan)
    out = out.dropna(subset=["symbol", "origin_date", "split", *target_cols])
    counts = out.groupby(["split", "origin_date"])["symbol"].transform("count")
    out = out[counts >= int(min_assets_per_date)].copy()
    return out


def add_naive_predictions(base: pd.DataFrame, horizon: int) -> pd.DataFrame:
    out = base.copy()
    for channel in CHANNELS:
        offset = 0.0 if channel == "close" else out[f"daily_{channel}_mean_20"].fillna(0.0)
        out[f"pred_current_price__{channel}"] = 0.0
        out[f"pred_drift20__{channel}"] = (
            float(horizon) * out["return_mean_20"].fillna(0.0)
            if channel == "close"
            else float(max(horizon - 1, 0)) * out["return_mean_20"].fillna(0.0) + offset
        )
        out[f"pred_momentum_h__{channel}"] = out[f"past_return_{horizon}"].fillna(0.0) + offset
        out[f"pred_reversal_h__{channel}"] = -out[f"past_return_{horizon}"].fillna(0.0) + offset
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
        model = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), Ridge(alpha=float(alpha)))
        model.fit(train[feature_cols], train[target_col])
        pred = model.predict(val[feature_cols])
        mae = float(np.mean(np.abs(val[target_col].to_numpy(dtype=float) - pred)))
        if mae < best_mae:
            best_alpha = float(alpha)
            best_mae = mae
    return best_alpha, best_mae


def add_ridge_predictions(
    features: pd.DataFrame,
    eval_base: pd.DataFrame,
    horizon: int,
    alphas: list[float],
) -> tuple[pd.DataFrame, list[dict[str, object]]]:
    out = eval_base.copy()
    feature_cols = [col for col in finlite_feature_columns() if col in features.columns]
    diagnostics: list[dict[str, object]] = []
    merged_index = out[["symbol", "origin_date"]].copy()
    for channel in CHANNELS:
        target_col = f"target_{channel}_{horizon}"
        train = features[features["split"] == "train"].replace([np.inf, -np.inf], np.nan).dropna(
            subset=feature_cols + [target_col]
        )
        val = features[features["split"] == "val"].replace([np.inf, -np.inf], np.nan).dropna(
            subset=feature_cols + [target_col]
        )
        if train.empty or val.empty:
            out[f"pred_ridge_kline__{channel}"] = np.nan
            continue
        best_alpha, best_val_mae = choose_ridge_alpha(train, val, feature_cols, target_col, alphas)
        train_val = pd.concat([train, val], ignore_index=True)
        model = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), Ridge(alpha=best_alpha))
        model.fit(train_val[feature_cols], train_val[target_col])
        eval_features = features[["symbol", "date", *feature_cols]].copy()
        eval_features["origin_date"] = pd.to_datetime(eval_features["date"]).dt.strftime("%Y-%m-%d")
        eval_features = merged_index.merge(eval_features, on=["symbol", "origin_date"], how="left")
        out[f"pred_ridge_kline__{channel}"] = model.predict(eval_features[feature_cols])
        diagnostics.append(
            {
                "model": "ridge_kline_price",
                "horizon": int(horizon),
                "channel": channel,
                "best_alpha": best_alpha,
                "val_mae": best_val_mae,
                "feature_count": len(feature_cols),
            }
        )
    return out, diagnostics


def load_patchtst_ensemble(metrics_dir: Path, label: str, prefix: str, seeds: list[int], horizons: list[int]) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    usecols = ["split", "symbol", "origin_date", "horizon", "pred_score"]
    for seed in seeds:
        path = metrics_dir / f"{prefix}_seed{seed}_directions.csv"
        if not path.exists():
            raise FileNotFoundError(path)
        frame = pd.read_csv(path, usecols=usecols)
        frame = frame[frame["split"].isin(["val", "test"]) & frame["horizon"].isin(horizons)].copy()
        frame["seed"] = int(seed)
        frame["ensemble_label"] = label
        frame["symbol"] = frame["symbol"].astype(str)
        frame["origin_date"] = pd.to_datetime(frame["origin_date"], errors="coerce").dt.strftime("%Y-%m-%d")
        frame["pred_score"] = pd.to_numeric(frame["pred_score"], errors="coerce")
        keys = ["split", "seed", "horizon", "origin_date"]
        frame["rank_score"] = frame.groupby(keys, sort=False)["pred_score"].rank(method="average", pct=True) - 0.5
        frames.append(frame[["ensemble_label", "split", "symbol", "origin_date", "horizon", "seed", "rank_score"]])
    combined = pd.concat(frames, ignore_index=True)
    return (
        combined.groupby(["ensemble_label", "split", "symbol", "origin_date", "horizon"], as_index=False)
        .agg(rank_score=("rank_score", "mean"), seed_count=("seed", "nunique"))
        .replace([np.inf, -np.inf], np.nan)
        .dropna(subset=["rank_score"])
    )


def add_patchtst_calibrated_predictions(
    eval_by_horizon: dict[int, pd.DataFrame],
    metrics_dir: Path,
    seeds: list[int],
    horizons: list[int],
) -> tuple[dict[int, pd.DataFrame], list[dict[str, object]]]:
    diagnostics: list[dict[str, object]] = []
    ensemble_frames = {
        label: load_patchtst_ensemble(metrics_dir, label, prefix, seeds, horizons)
        for label, prefix in PATCHTST_ENSEMBLES.items()
    }
    for label, ensemble in ensemble_frames.items():
        for horizon in horizons:
            base = eval_by_horizon[horizon]
            joined = base.merge(
                ensemble[ensemble["horizon"].astype(int) == int(horizon)],
                on=["split", "symbol", "origin_date"],
                how="left",
            )
            for channel in CHANNELS:
                target_col = f"target_{channel}_{horizon}"
                pred_col = f"pred_{label}__{channel}"
                val = joined[joined["split"] == "val"].dropna(subset=["rank_score", target_col])
                if val.empty:
                    joined[pred_col] = np.nan
                    continue
                intercept, slope = fit_affine(val["rank_score"].to_numpy(dtype=float), val[target_col].to_numpy(dtype=float))
                joined[pred_col] = intercept + slope * joined["rank_score"].to_numpy(dtype=float)
                diagnostics.append(
                    {
                        "model": f"{label}_price_calibrated",
                        "horizon": int(horizon),
                        "channel": channel,
                        "calibration_intercept": intercept,
                        "calibration_slope": slope,
                        "val_sample_count": int(len(val)),
                    }
                )
            keep_new = ["symbol", "origin_date", *[f"pred_{label}__{channel}" for channel in CHANNELS]]
            eval_by_horizon[horizon] = eval_by_horizon[horizon].merge(
                joined[keep_new], on=["symbol", "origin_date"], how="left"
            )

    for horizon, source_label in LOCKED_RETURN_SELECTOR.items():
        if horizon not in eval_by_horizon:
            continue
        for channel in CHANNELS:
            eval_by_horizon[horizon][f"pred_patchtst_locked_return_selector__{channel}"] = eval_by_horizon[horizon][
                f"pred_{source_label}__{channel}"
            ]
    return eval_by_horizon, diagnostics


def summarize_model_channel(frame: pd.DataFrame, model: str, horizon: int, channel: str, pred_col: str) -> dict[str, object]:
    target_col = f"target_{channel}_{horizon}"
    data = frame[frame["split"] == "test"][["origin_date", "symbol", target_col, pred_col]].copy()
    data = data.replace([np.inf, -np.inf], np.nan).dropna()
    if data.empty:
        return {
            "model": model,
            "horizon": int(horizon),
            "channel": channel,
            "sample_count": 0,
            "date_count": 0,
            "mae": np.nan,
            "rmse": np.nan,
            "ic": np.nan,
            "rankic": np.nan,
            "date_mean_ic": np.nan,
            "date_mean_rankic": np.nan,
            "relative_mae_vs_current_price": np.nan,
        }
    y = data[target_col].to_numpy(dtype=float)
    pred = data[pred_col].to_numpy(dtype=float)
    by_date: list[dict[str, object]] = []
    for origin_date, group in data.groupby("origin_date", sort=False):
        if len(group) < 2:
            continue
        yy = group[target_col].to_numpy(dtype=float)
        pp = group[pred_col].to_numpy(dtype=float)
        by_date.append(
            {
                "origin_date": origin_date,
                "date_ic": pearson_np(yy, pp),
                "date_rankic": spearman_np(yy, pp),
                "asset_count": int(len(group)),
            }
        )
    date_frame = pd.DataFrame(by_date)
    return {
        "model": model,
        "horizon": int(horizon),
        "channel": channel,
        "sample_count": int(len(data)),
        "date_count": int(date_frame["origin_date"].nunique()) if not date_frame.empty else 0,
        "mae": float(np.mean(np.abs(y - pred))),
        "rmse": float(np.sqrt(np.mean((y - pred) ** 2))),
        "ic": pearson_np(y, pred),
        "rankic": spearman_np(y, pred),
        "date_mean_ic": float(date_frame["date_ic"].mean()) if not date_frame.empty else np.nan,
        "date_mean_rankic": float(date_frame["date_rankic"].mean()) if not date_frame.empty else np.nan,
        "relative_mae_vs_current_price": float(np.mean(np.abs(y - pred)) / np.mean(np.abs(y))),
    }


def summarize_all(eval_by_horizon: dict[int, pd.DataFrame]) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows: list[dict[str, object]] = []
    for horizon, frame in eval_by_horizon.items():
        pred_cols = [col for col in frame.columns if col.startswith("pred_") and "__" in col]
        for pred_col in pred_cols:
            model, channel = pred_col.removeprefix("pred_").split("__", 1)
            rows.append(summarize_model_channel(frame, model, horizon, channel, pred_col))
    channel_summary = pd.DataFrame(rows)
    aggregate = (
        channel_summary.groupby(["model", "horizon"], as_index=False)
        .agg(
            channel_count=("channel", "nunique"),
            mean_mae=("mae", "mean"),
            mean_relative_mae_vs_current_price=("relative_mae_vs_current_price", "mean"),
            mean_date_ic=("date_mean_ic", "mean"),
            mean_date_rankic=("date_mean_rankic", "mean"),
            mean_rankic=("rankic", "mean"),
            sample_count=("sample_count", "min"),
            date_count=("date_count", "min"),
        )
        .sort_values(["horizon", "mean_relative_mae_vs_current_price", "model"])
    )
    return channel_summary.sort_values(["horizon", "channel", "mae", "model"]), aggregate


def write_report(path: Path, channel_summary: pd.DataFrame, aggregate: pd.DataFrame, diagnostics: pd.DataFrame, args: argparse.Namespace) -> None:
    aggregate_cols = [
        "horizon",
        "model",
        "mean_relative_mae_vs_current_price",
        "mean_mae",
        "mean_date_rankic",
        "mean_date_ic",
        "channel_count",
        "sample_count",
        "date_count",
    ]
    channel_cols = [
        "horizon",
        "channel",
        "model",
        "relative_mae_vs_current_price",
        "mae",
        "date_mean_rankic",
        "date_mean_ic",
        "sample_count",
    ]
    best_mae = aggregate.sort_values(["horizon", "mean_relative_mae_vs_current_price"]).groupby("horizon").head(1)
    best_rankic = aggregate.sort_values(["horizon", "mean_date_rankic"], ascending=[True, False]).groupby("horizon").head(1)
    lines = [
        "# P60.4 OHLC Price-Series Benchmark",
        "",
        "This benchmark evaluates future OHLC price channels on the same all-A 300 P51 split.",
        "",
        "Target definition:",
        "- `target_open_h = log(open[t+h] / close[t])`",
        "- `target_high_h = log(high[t+h] / close[t])`",
        "- `target_low_h = log(low[t+h] / close[t])`",
        "- `target_close_h = log(close[t+h] / close[t])`",
        "",
        "Lower relative MAE is better. `1.0` means equal to the current-price baseline. IC/RankIC are averaged by target origin date.",
        "",
        "## Best By Relative MAE",
        "",
        markdown_table(best_mae, aggregate_cols),
        "",
        "## Best By Date RankIC",
        "",
        markdown_table(best_rankic, aggregate_cols),
        "",
        "## Aggregate Summary",
        "",
        markdown_table(aggregate, aggregate_cols),
        "",
        "## Channel Summary",
        "",
        markdown_table(channel_summary.sort_values(["horizon", "channel", "relative_mae_vs_current_price", "model"]), channel_cols, max_rows=96),
        "",
        "## Ridge / Calibration Diagnostics",
        "",
        markdown_table(diagnostics, list(diagnostics.columns), max_rows=80) if not diagnostics.empty else "(empty)",
        "",
        "## Interpretation",
        "",
        "- This is closer to Kronos price forecasting than the earlier future-return-only RankIC table, but it is still daily all-A data rather than Kronos-scale multi-market K-line pretraining.",
        "- Current-price / drift baselines are intentionally strong for point MAE, because future prices often stay close to the current close in log space.",
        "- PatchTST rows test whether the return-ranking TSFM score can be calibrated into OHLC price-channel forecasts without retraining a native price decoder.",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    horizons = [int(h) for h in args.horizons]
    features = load_features(args.features, horizons)

    eval_by_horizon: dict[int, pd.DataFrame] = {}
    diagnostics: list[dict[str, object]] = []
    for horizon in horizons:
        base = make_eval_base(features, horizon, args.min_assets_per_date)
        base = add_naive_predictions(base, horizon)
        base, ridge_diag = add_ridge_predictions(features, base, horizon, args.alphas)
        eval_by_horizon[horizon] = base
        diagnostics.extend(ridge_diag)

    eval_by_horizon, patch_diag = add_patchtst_calibrated_predictions(
        eval_by_horizon,
        args.metrics_dir,
        args.seeds,
        horizons,
    )
    diagnostics.extend(patch_diag)
    channel_summary, aggregate = summarize_all(eval_by_horizon)
    diagnostics_frame = pd.DataFrame(diagnostics)

    args.metrics_dir.mkdir(parents=True, exist_ok=True)
    channel_path = args.metrics_dir / f"{args.output_prefix}_channel_summary.csv"
    aggregate_path = args.metrics_dir / f"{args.output_prefix}_aggregate_summary.csv"
    diagnostics_path = args.metrics_dir / f"{args.output_prefix}_diagnostics.csv"
    report_path = args.metrics_dir / f"{args.output_prefix}_report.md"
    channel_summary.to_csv(channel_path, index=False, float_format="%.12g")
    aggregate.to_csv(aggregate_path, index=False, float_format="%.12g")
    diagnostics_frame.to_csv(diagnostics_path, index=False, float_format="%.12g")
    write_report(report_path, channel_summary, aggregate, diagnostics_frame, args)
    print(f"wrote {channel_path}")
    print(f"wrote {aggregate_path}")
    print(f"wrote {diagnostics_path}")
    print(f"wrote {report_path}")
    print(aggregate.head(30).to_string(index=False))


if __name__ == "__main__":
    main()
