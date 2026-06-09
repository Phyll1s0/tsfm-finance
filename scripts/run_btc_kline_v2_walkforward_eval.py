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
    "is_crypto",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate our FinLite/K-line v2 features on BTC-USD h-step final-return "
            "walk-forward windows."
        )
    )
    parser.add_argument(
        "--data",
        default=str(PROJECT_ROOT / "data" / "processed" / "yfinance_daily_ohlcv.csv"),
    )
    parser.add_argument("--symbol", default="BTC-USD")
    parser.add_argument("--horizon", type=int, default=30)
    parser.add_argument("--context-length", type=int, default=512)
    parser.add_argument("--target-start-min", default="2024-01-01")
    parser.add_argument("--target-start-max", default=None)
    parser.add_argument("--calendar-step", type=int, default=90)
    parser.add_argument("--max-windows", type=int, default=4)
    parser.add_argument("--validation-size", type=int, default=180)
    parser.add_argument("--min-train-rows", type=int, default=365)
    parser.add_argument("--alphas", nargs="+", type=float, default=[0.01, 0.1, 1.0, 10.0, 100.0])
    parser.add_argument("--train-end", default="2021-12-31")
    parser.add_argument("--val-end", default="2023-12-31")
    parser.add_argument("--output-prefix", default="btc_usd_finlite_kline_v2_walkforward_h30")
    return parser.parse_args()


def prepare_ohlcv(path: Path, symbol: str) -> pd.DataFrame:
    raw = pd.read_csv(path)
    raw["date"] = pd.to_datetime(raw["date"])
    raw = raw[raw["symbol"].astype(str) == symbol].copy()
    if raw.empty:
        raise SystemExit(f"No rows found for symbol={symbol} in {path}")
    for column in ["open", "high", "low", "close", "volume"]:
        raw[column] = pd.to_numeric(raw[column], errors="coerce")
    raw = raw.dropna(subset=["open", "high", "low", "close"]).sort_values("date").reset_index(drop=True)
    if raw.empty:
        raise SystemExit(f"No usable OHLCV rows for symbol={symbol}")
    return raw


def add_target_end_date(features: pd.DataFrame, horizon: int) -> pd.DataFrame:
    features = features.sort_values(["symbol", "date"]).copy()
    features["target_end_date"] = features.groupby("symbol")["date"].shift(-horizon)
    return features


def select_target_starts(
    raw: pd.DataFrame,
    context_length: int,
    horizon: int,
    target_start_min: str,
    target_start_max: str | None,
    calendar_step: int,
    max_windows: int,
) -> list[pd.Timestamp]:
    start_min = pd.Timestamp(target_start_min)
    start_max = pd.Timestamp(target_start_max) if target_start_max else None
    candidates: list[pd.Timestamp] = []
    for idx, row in raw.iterrows():
        date = pd.Timestamp(row["date"])
        if date < start_min or (start_max is not None and date > start_max):
            continue
        if idx >= context_length and idx + horizon <= len(raw):
            candidates.append(date)
    selected = candidates[::calendar_step]
    return selected[:max_windows]


def choose_alpha(
    train: pd.DataFrame,
    val: pd.DataFrame,
    feature_cols: list[str],
    target_col: str,
    alphas: list[float],
) -> float:
    if val.empty:
        return alphas[-1]
    best_alpha = alphas[0]
    best_mae = float("inf")
    for alpha in alphas:
        model = make_pipeline(StandardScaler(), Ridge(alpha=alpha))
        model.fit(train[feature_cols], train[target_col])
        pred = model.predict(val[feature_cols])
        score = mae(val[target_col].to_numpy(dtype=float), pred)
        if score < best_mae:
            best_alpha = alpha
            best_mae = score
    return best_alpha


def fit_predict_ridge(
    data: pd.DataFrame,
    row: pd.DataFrame,
    feature_cols: list[str],
    target_col: str,
    alphas: list[float],
    validation_size: int,
    min_train_rows: int,
) -> tuple[float, float, int]:
    if len(data) < min_train_rows:
        raise ValueError(f"not enough training rows: {len(data)} < {min_train_rows}")
    val_size = min(validation_size, max(0, len(data) // 4))
    if val_size:
        train = data.iloc[:-val_size].copy()
        val = data.iloc[-val_size:].copy()
    else:
        train = data.copy()
        val = data.iloc[0:0].copy()
    alpha = choose_alpha(train, val, feature_cols, target_col, alphas)
    model = make_pipeline(StandardScaler(), Ridge(alpha=alpha))
    model.fit(data[feature_cols], data[target_col])
    return float(model.predict(row[feature_cols])[0]), float(alpha), len(feature_cols)


def evaluate_summary(window_rows: pd.DataFrame) -> pd.DataFrame:
    summaries: list[dict] = []
    zero_mae = None
    if "zero_return" in set(window_rows["model"]):
        zero = window_rows[window_rows["model"] == "zero_return"]
        zero_mae = mae(zero["true_return"], zero["pred_return"])
    for model, group in window_rows.groupby("model", sort=False):
        y_true = group["true_return"].to_numpy(dtype=float)
        y_pred = group["pred_return"].to_numpy(dtype=float)
        model_mae = mae(y_true, y_pred)
        direction_mask = y_pred != 0
        direction_acc = (
            float((np.sign(y_true[direction_mask]) == np.sign(y_pred[direction_mask])).mean())
            if direction_mask.any()
            else float("nan")
        )
        rel = model_mae / zero_mae if zero_mae and np.isfinite(zero_mae) and zero_mae != 0 else float("nan")
        summaries.append(
            {
                "model": model,
                "final_return_mae": model_mae,
                "final_return_rmse": rmse(y_true, y_pred),
                "directional_accuracy": direction_acc,
                "sample_count": int(len(group)),
                "avg_true_return": float(np.mean(y_true)),
                "avg_pred_return": float(np.mean(y_pred)),
                "relative_mae_vs_zero_return": rel,
                "improvement_vs_zero_return_pct": (1.0 - rel) * 100.0 if np.isfinite(rel) else float("nan"),
                "avg_alpha": float(group["alpha"].dropna().mean()) if group["alpha"].notna().any() else float("nan"),
                "feature_count": int(group["feature_count"].dropna().max())
                if group["feature_count"].notna().any()
                else 0,
            }
        )
    return pd.DataFrame(summaries).sort_values("final_return_mae").reset_index(drop=True)


def dataframe_to_markdown(frame: pd.DataFrame) -> str:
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
                if np.isnan(value):
                    values.append("")
                else:
                    values.append(f"{value:.6g}")
            else:
                values.append(str(value))
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines)


def main() -> None:
    args = parse_args()
    raw = prepare_ohlcv(Path(args.data), args.symbol)
    features = build_financial_features(
        raw,
        horizons=[args.horizon],
        market_symbols=[args.symbol],
        train_end=args.train_end,
        val_end=args.val_end,
    )
    features = add_target_end_date(features, args.horizon)
    target_col = f"target_return_{args.horizon}"
    kline_cols = [col for col in finlite_feature_columns() if col in features.columns]
    return_cols = [col for col in RETURN_VOL_FEATURES if col in features.columns]
    feature_sets = {
        "return_vol_ridge": return_cols,
        "kline_v2_ridge": kline_cols,
    }
    target_starts = select_target_starts(
        raw,
        args.context_length,
        args.horizon,
        args.target_start_min,
        args.target_start_max,
        args.calendar_step,
        args.max_windows,
    )
    if not target_starts:
        raise SystemExit("No walk-forward windows selected.")

    rows: list[dict] = []
    for window_id, target_start in enumerate(target_starts):
        target_positions = np.flatnonzero(raw["date"].to_numpy() == np.datetime64(target_start))
        if len(target_positions) == 0:
            continue
        target_idx = int(target_positions[0])
        origin_idx = target_idx - 1
        origin_date = pd.Timestamp(raw.iloc[origin_idx]["date"])
        target_end = pd.Timestamp(raw.iloc[target_idx + args.horizon - 1]["date"])
        origin_close = float(raw.iloc[origin_idx]["close"])
        true_close = float(raw.iloc[target_idx + args.horizon - 1]["close"])
        true_return = float(np.log(true_close / origin_close))

        scoring_row = features[features["date"] == origin_date].copy()
        if scoring_row.empty:
            continue

        available = features[
            (features["target_end_date"].notna())
            & (features["target_end_date"] <= origin_date)
            & (features[target_col].notna())
        ].copy()
        historical_mean = float(available[target_col].mean()) if not available.empty else 0.0

        baseline_specs = [
            ("zero_return", 0.0, float("nan"), 0),
            ("historical_mean_return", historical_mean, float("nan"), 0),
        ]
        for model_name, pred, alpha, feature_count in baseline_specs:
            rows.append(
                {
                    "model": model_name,
                    "window_id": window_id,
                    "symbol": args.symbol,
                    "origin_date": origin_date.date().isoformat(),
                    "target_start": target_start.date().isoformat(),
                    "target_end": target_end.date().isoformat(),
                    "true_return": true_return,
                    "pred_return": pred,
                    "abs_error": abs(true_return - pred),
                    "direction_correct": np.sign(true_return) == np.sign(pred) if pred != 0 else np.nan,
                    "alpha": alpha,
                    "feature_count": feature_count,
                    "train_rows": int(len(available)),
                }
            )

        for model_name, feature_cols in feature_sets.items():
            model_data = available.dropna(subset=feature_cols + [target_col]).copy()
            model_row = scoring_row.dropna(subset=feature_cols).copy()
            if model_data.empty or model_row.empty:
                continue
            pred, alpha, feature_count = fit_predict_ridge(
                model_data,
                model_row,
                feature_cols,
                target_col,
                args.alphas,
                args.validation_size,
                args.min_train_rows,
            )
            rows.append(
                {
                    "model": model_name,
                    "window_id": window_id,
                    "symbol": args.symbol,
                    "origin_date": origin_date.date().isoformat(),
                    "target_start": target_start.date().isoformat(),
                    "target_end": target_end.date().isoformat(),
                    "true_return": true_return,
                    "pred_return": pred,
                    "abs_error": abs(true_return - pred),
                    "direction_correct": np.sign(true_return) == np.sign(pred) if pred != 0 else np.nan,
                    "alpha": alpha,
                    "feature_count": feature_count,
                    "train_rows": int(len(model_data)),
                }
            )

    window_rows = pd.DataFrame(rows)
    if window_rows.empty:
        raise SystemExit("No model rows generated.")
    summary = evaluate_summary(window_rows)

    metrics_dir = PROJECT_ROOT / "results" / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    prefix = args.output_prefix
    windows_path = metrics_dir / f"{prefix}_windows.csv"
    summary_path = metrics_dir / f"{prefix}_summary.csv"
    report_path = metrics_dir / f"{prefix}_report.md"
    window_rows.to_csv(windows_path, index=False)
    summary.to_csv(summary_path, index=False)

    lines = [
        "# BTC-USD K-line v2 Walk-forward Benchmark",
        "",
        f"symbol: `{args.symbol}`",
        f"horizon: `{args.horizon}` final log-return days",
        f"data: `{args.data}`",
        f"data_range: `{raw['date'].min().date().isoformat()}` to `{raw['date'].max().date().isoformat()}`",
        f"target_starts: `{', '.join(date.date().isoformat() for date in target_starts)}`",
        "",
        "This evaluates final h-day log return, not the full 30-step price path used by Chronos/Kronos path metrics.",
        "",
        dataframe_to_markdown(summary),
        "",
        "Interpretation: research benchmark only, not investment advice.",
    ]
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(summary.to_string(index=False))
    print(f"Saved summary: {summary_path}")
    print(f"Saved windows: {windows_path}")
    print(f"Saved report: {report_path}")


if __name__ == "__main__":
    main()
