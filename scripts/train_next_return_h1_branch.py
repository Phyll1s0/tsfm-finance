from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(PROJECT_ROOT / ".cache" / "matplotlib"))

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train a dedicated h1 next-return branch and convert predictions to next-close estimates."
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
    parser.add_argument("--include-hgb", action="store_true")
    parser.add_argument("--top-k", type=int, default=15)
    parser.add_argument(
        "--manifest",
        default=str(PROJECT_ROOT / "configs" / "stock_universes.csv"),
    )
    parser.add_argument("--output-prefix", default="personal_watchlist_next_return_h1_branch")
    return parser.parse_args()


def load_manifest(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame(columns=["symbol", "name", "region", "theme", "baskets"])
    manifest = pd.read_csv(path)
    keep = [col for col in ["symbol", "name", "region", "theme", "baskets"] if col in manifest.columns]
    return manifest[keep].drop_duplicates("symbol")


def choose_alpha(train: pd.DataFrame, val: pd.DataFrame, feature_cols: list[str], target_col: str, alphas: list[float]) -> float:
    if val.empty:
        return alphas[-1]
    best_alpha = alphas[0]
    best_score = float("inf")
    for alpha in alphas:
        model = make_pipeline(StandardScaler(), Ridge(alpha=alpha))
        model.fit(train[feature_cols], train[target_col])
        pred = model.predict(val[feature_cols])
        score = mae(val[target_col], pred)
        if score < best_score:
            best_alpha = alpha
            best_score = score
    return best_alpha


def build_hgb(seed: int = 7) -> HistGradientBoostingRegressor:
    return HistGradientBoostingRegressor(
        max_iter=220,
        learning_rate=0.035,
        max_leaf_nodes=15,
        min_samples_leaf=40,
        l2_regularization=0.05,
        random_state=seed,
    )


def prediction_frame(frame: pd.DataFrame, pred: np.ndarray, model_name: str) -> pd.DataFrame:
    out = frame[["symbol", "date", "close"]].copy()
    out["model"] = model_name
    out["true_return"] = frame["target"].to_numpy(dtype=float)
    out["pred_return"] = np.asarray(pred, dtype=float)
    out["true_next_close"] = out["close"] * np.exp(out["true_return"])
    out["pred_next_close"] = out["close"] * np.exp(out["pred_return"])
    out["return_abs_error"] = (out["true_return"] - out["pred_return"]).abs()
    out["price_abs_error"] = (out["true_next_close"] - out["pred_next_close"]).abs()
    out["direction_correct"] = np.where(
        out["pred_return"] != 0,
        np.sign(out["true_return"]) == np.sign(out["pred_return"]),
        np.nan,
    )
    return out


def summarize_predictions(preds: pd.DataFrame, zero_reference: pd.DataFrame) -> pd.DataFrame:
    zero_return_mae = mae(zero_reference["true_return"], zero_reference["pred_return"])
    zero_price_mae = mae(zero_reference["true_next_close"], zero_reference["pred_next_close"])
    rows: list[dict] = []
    for model, group in preds.groupby("model", sort=False):
        return_mae = mae(group["true_return"], group["pred_return"])
        price_mae = mae(group["true_next_close"], group["pred_next_close"])
        direction = group["direction_correct"].dropna()
        rows.append(
            {
                "model": model,
                "return_mae": return_mae,
                "return_rmse": rmse(group["true_return"], group["pred_return"]),
                "price_mae": price_mae,
                "directional_accuracy": float(direction.mean()) if not direction.empty else float("nan"),
                "sample_count": int(len(group)),
                "avg_true_return": float(group["true_return"].mean()),
                "avg_pred_return": float(group["pred_return"].mean()),
                "relative_return_mae_vs_zero": return_mae / zero_return_mae if zero_return_mae else float("nan"),
                "relative_price_mae_vs_zero": price_mae / zero_price_mae if zero_price_mae else float("nan"),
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
        raise ValueError("No latest rows available for next-return scoring.")
    return pd.DataFrame(rows).reset_index(drop=True)


def add_latest_scores(
    latest: pd.DataFrame,
    pred: np.ndarray,
    model_name: str,
    manifest: pd.DataFrame,
) -> pd.DataFrame:
    scored = latest[["symbol", "date", "close", "volume"]].copy()
    scored = scored.rename(columns={"date": "as_of_date", "close": "current_close"})
    scored["as_of_date"] = pd.to_datetime(scored["as_of_date"]).dt.date.astype(str)
    scored["model"] = model_name
    scored["pred_return_1"] = np.asarray(pred, dtype=float)
    scored["pred_pct_change_1"] = np.expm1(scored["pred_return_1"])
    scored["pred_next_close"] = scored["current_close"] * np.exp(scored["pred_return_1"])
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
                "region",
                "theme",
                "as_of_date",
                "current_close",
                "pred_next_close",
                "pred_pct_change_1",
            ]
            if col in scored.columns
        ]
        scored = scored[front + [col for col in scored.columns if col not in front]]
    return scored


def main() -> None:
    args = parse_args()
    if args.horizon != 1:
        raise SystemExit("This branch is intentionally for h1 next-return training.")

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
        "return_vol_ridge_raw_h1": [col for col in RETURN_VOL_FEATURES if col in features.columns],
        "kline_v2_ridge_raw_h1": [col for col in finlite_feature_columns() if col in features.columns],
    }
    if args.include_hgb:
        feature_sets["kline_v2_hgb_raw_h1"] = feature_sets["kline_v2_ridge_raw_h1"]

    all_feature_cols = sorted(set().union(*feature_sets.values()))
    data = features.dropna(subset=all_feature_cols + [target_col]).copy()
    data = data.rename(columns={target_col: "target"})
    train = data[data["split"] == "train"].copy()
    val = data[data["split"] == "val"].copy()
    train_val = data[data["split"].isin(["train", "val"])].copy()
    test = data[data["split"] == "test"].copy()
    if train.empty or val.empty or test.empty:
        raise SystemExit("Expected non-empty train, val, and test splits.")

    model_preds: list[pd.DataFrame] = []
    zero_test = prediction_frame(test, np.zeros(len(test), dtype=float), "zero_return")
    global_mean = float(train_val["target"].mean())
    symbol_mean_map = train_val.groupby("symbol")["target"].mean().to_dict()
    symbol_mean = test["symbol"].map(symbol_mean_map).fillna(global_mean).to_numpy(dtype=float)
    model_preds.extend(
        [
            zero_test,
            prediction_frame(test, np.full(len(test), global_mean, dtype=float), "train_val_mean_return"),
            prediction_frame(test, symbol_mean, "symbol_train_val_mean_return"),
        ]
    )

    fitted_models: dict[str, tuple[object, list[str]]] = {}
    latest_feature_cols = feature_sets["kline_v2_ridge_raw_h1"]
    selected_latest_model = "kline_v2_ridge_raw_h1"

    for model_name, feature_cols in feature_sets.items():
        fit_train = train.dropna(subset=feature_cols + ["target"])
        fit_val = val.dropna(subset=feature_cols + ["target"])
        fit_train_val = train_val.dropna(subset=feature_cols + ["target"])
        fit_test = test.dropna(subset=feature_cols + ["target"])
        if fit_train.empty or fit_train_val.empty or fit_test.empty:
            continue
        if "hgb" in model_name:
            model = build_hgb()
            model.fit(fit_train_val[feature_cols], fit_train_val["target"])
        else:
            alpha = choose_alpha(fit_train, fit_val, feature_cols, "target", args.alphas)
            model = make_pipeline(StandardScaler(), Ridge(alpha=alpha))
            model.fit(fit_train_val[feature_cols], fit_train_val["target"])
        pred = model.predict(fit_test[feature_cols])
        model_preds.append(prediction_frame(fit_test, pred, model_name))
        fitted_models[model_name] = (model, feature_cols)

    predictions = pd.concat(model_preds, ignore_index=True)
    summary = summarize_predictions(predictions, zero_test)

    metrics_dir = PROJECT_ROOT / "results" / "metrics"
    scores_dir = PROJECT_ROOT / "results" / "scores"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    scores_dir.mkdir(parents=True, exist_ok=True)
    prefix = args.output_prefix
    summary_path = metrics_dir / f"{prefix}_summary.csv"
    predictions_path = metrics_dir / f"{prefix}_test_predictions.csv"
    report_path = metrics_dir / f"{prefix}_report.md"
    summary.to_csv(summary_path, index=False)
    predictions.to_csv(predictions_path, index=False)

    manifest = load_manifest(Path(args.manifest))
    if selected_latest_model not in fitted_models:
        selected_latest_model = next(iter(fitted_models))
    latest_model, latest_feature_cols = fitted_models[selected_latest_model]
    latest = select_latest_rows(features, latest_feature_cols, as_of, args.allow_stale_days)
    latest_pred = latest_model.predict(latest[latest_feature_cols])
    latest_scores = add_latest_scores(latest, latest_pred, selected_latest_model, manifest)
    score_path = scores_dir / f"{prefix}_{as_of.date().isoformat()}_scores.csv"
    latest_scores.to_csv(score_path, index=False)

    top_cols = [
        col
        for col in [
            "rank_by_pred_return",
            "symbol",
            "name",
            "theme",
            "current_close",
            "pred_next_close",
            "pred_pct_change_1",
        ]
        if col in latest_scores.columns
    ]
    report_lines = [
        "# H1 Next-return Branch",
        "",
        f"data: `{args.data}`",
        f"as_of_date: `{as_of.date().isoformat()}`",
        f"target: `target_return_1 = log(close[t+1] / close[t])`",
        f"train: `<= {args.train_end}`; val: `({args.train_end}, {args.val_end}]`; test: `> {args.val_end}`",
        "",
        "## Test Summary",
        "",
        safe_markdown_table(summary),
        "",
        "## Latest Top Predictions",
        "",
        safe_markdown_table(latest_scores.head(args.top_k)[top_cols]),
        "",
        "Interpretation: research next-return branch only, not investment advice.",
    ]
    report_path.write_text("\n".join(report_lines) + "\n", encoding="utf-8")

    print(summary.to_string(index=False))
    print("\nLatest top predictions:")
    print(latest_scores.head(args.top_k)[top_cols].to_string(index=False))
    print(f"\nSaved summary: {summary_path}")
    print(f"Saved predictions: {predictions_path}")
    print(f"Saved latest scores: {score_path}")
    print(f"Saved report: {report_path}")


if __name__ == "__main__":
    main()
