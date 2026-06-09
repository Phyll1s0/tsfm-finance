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
SCRIPT_ROOT = PROJECT_ROOT / "scripts"
if str(SCRIPT_ROOT) not in sys.path:
    sys.path.insert(0, str(SCRIPT_ROOT))

from summarize_rank_ic import summarize_by_model, summarize_rank_ic
from train_mid_horizon_residual_adaptation import RETURN_VOL_FEATURES
from tsfm_finance.data.features import build_financial_features, finlite_feature_columns
from tsfm_finance.data.universe import merge_symbol_lists, select_symbols_from_manifest
from tsfm_finance.evaluation.metrics import mae, rmse


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate FinLite/K-line Ridge on the exact Kronos paper-aligned calendar windows."
    )
    parser.add_argument(
        "--data",
        default=str(PROJECT_ROOT / "data" / "processed" / "yfinance_personal_watchlist_daily_ohlcv_latest.csv"),
    )
    parser.add_argument("--symbols", nargs="+", default=None)
    parser.add_argument("--symbols-file", default=str(PROJECT_ROOT / "configs" / "stock_universes.csv"))
    parser.add_argument("--universe", nargs="+", default=None)
    parser.add_argument(
        "--kronos-directions",
        required=True,
        help="Kronos directions CSV. Evaluation rows are aligned by symbol/context_end/target_end.",
    )
    parser.add_argument("--horizon", type=int, default=12)
    parser.add_argument("--train-end", default="2021-12-31")
    parser.add_argument("--val-end", default="2023-12-31")
    parser.add_argument("--alphas", type=float, nargs="+", default=[0.01, 0.1, 1.0, 10.0, 100.0, 1000.0])
    parser.add_argument("--min-assets", type=int, default=8)
    parser.add_argument("--long-short-fraction", type=float, default=0.2)
    parser.add_argument("--output-prefix", required=True)
    return parser.parse_args()


def resolve_symbols(args: argparse.Namespace) -> list[str] | None:
    manifest_symbols: list[str] | None = None
    if args.symbols_file or args.universe:
        manifest_symbols = select_symbols_from_manifest(
            path=args.symbols_file,
            baskets=args.universe,
        )
    return merge_symbol_lists(manifest_symbols, args.symbols) or None


def add_training_target(data: pd.DataFrame, target_col: str) -> pd.DataFrame:
    out = data.copy()
    grouped = out.groupby("date")[target_col]
    out["train_target"] = out[target_col] - grouped.transform("mean")
    return out


def fit_ridge(frame: pd.DataFrame, feature_cols: list[str], target_col: str, alpha: float):
    model = make_pipeline(StandardScaler(), Ridge(alpha=alpha))
    model.fit(frame[feature_cols], frame[target_col])
    return model


def make_direction_frame(
    frame: pd.DataFrame,
    pred: np.ndarray,
    model_name: str,
    horizon: int,
) -> pd.DataFrame:
    out = frame[
        [
            "symbol",
            "window_id",
            "context_start",
            "context_end",
            "target_start",
            "target_end",
            "true_return",
        ]
    ].copy()
    out["model"] = model_name
    out["horizon"] = horizon
    out["pred_return"] = np.asarray(pred, dtype=float)
    out["direction_correct"] = np.where(
        out["pred_return"] != 0,
        np.sign(out["true_return"]) == np.sign(out["pred_return"]),
        np.nan,
    )
    out["split"] = "paper_aligned_test"
    return out


def summarize_point_metrics(directions: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for model_name, frame in directions.groupby("model", sort=False):
        pred = frame["pred_return"].to_numpy(dtype=float)
        true = frame["true_return"].to_numpy(dtype=float)
        mask = pred != 0
        rows.append(
            {
                "model": model_name,
                "mae": mae(true, pred),
                "rmse": rmse(true, pred),
                "directional_accuracy": float(
                    (np.sign(true[mask]) == np.sign(pred[mask])).mean()
                )
                if mask.any()
                else np.nan,
                "sample_count": int(mask.sum()),
                "avg_true_return": float(np.mean(true)),
                "avg_pred_return": float(np.mean(pred)),
            }
        )
    return pd.DataFrame(rows).sort_values("mae")


def rankic_tables(
    directions: pd.DataFrame,
    min_assets: int,
    long_short_fraction: float,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = summarize_rank_ic(
        directions=directions,
        group_col="target_end",
        min_assets=min_assets,
        long_short_fraction=long_short_fraction,
    )
    summary = summarize_by_model(rows)
    return rows, summary


def choose_alpha_by_val_rankic(
    train: pd.DataFrame,
    val: pd.DataFrame,
    feature_cols: list[str],
    target_col: str,
    alphas: list[float],
    model_name: str,
    horizon: int,
    min_assets: int,
    long_short_fraction: float,
) -> float:
    best_alpha = alphas[0]
    best_score = float("-inf")
    for alpha in alphas:
        model = fit_ridge(train, feature_cols, target_col, alpha)
        pred = model.predict(val[feature_cols])
        val_frame = val.copy()
        val_frame["window_id"] = val_frame.groupby("date").ngroup()
        val_frame["context_start"] = pd.NaT
        val_frame["context_end"] = val_frame["date"]
        val_frame["target_start"] = pd.NaT
        val_frame["target_end"] = val_frame["target_end_date"]
        val_frame["true_return"] = val_frame["target"]
        directions = make_direction_frame(val_frame, pred, model_name, horizon)
        _, summary = rankic_tables(directions, min_assets, long_short_fraction)
        if summary.empty:
            continue
        score = float(summary.iloc[0]["mean_rank_ic"])
        if pd.notna(score) and score > best_score:
            best_alpha = alpha
            best_score = score
    return best_alpha


def load_eval_keys(path: Path) -> pd.DataFrame:
    directions = pd.read_csv(path)
    directions = directions[directions["model"] != "zero_return"].copy()
    keep = [
        "symbol",
        "window_id",
        "context_start",
        "context_end",
        "target_start",
        "target_end",
        "true_return",
    ]
    missing = set(keep) - set(directions.columns)
    if missing:
        raise SystemExit(f"Kronos directions missing columns: {sorted(missing)}")
    out = directions[keep].drop_duplicates(["symbol", "window_id", "context_end", "target_end"]).copy()
    for column in ["context_start", "context_end", "target_start", "target_end"]:
        out[column] = pd.to_datetime(out[column])
    out["true_return"] = pd.to_numeric(out["true_return"], errors="coerce")
    return out.dropna(subset=["true_return"]).reset_index(drop=True)


def main() -> None:
    args = parse_args()
    horizon = int(args.horizon)
    raw = pd.read_csv(args.data)
    symbols = resolve_symbols(args)
    if symbols is not None:
        raw = raw[raw["symbol"].isin(symbols)].copy()
    if raw.empty:
        raise SystemExit("No OHLCV rows left after applying symbol filters.")
    raw["date"] = pd.to_datetime(raw["date"])
    for column in ["open", "high", "low", "close", "volume"]:
        raw[column] = pd.to_numeric(raw[column], errors="coerce")
    raw = raw.dropna(subset=["open", "high", "low", "close"]).copy()

    features = build_financial_features(
        raw,
        horizons=[horizon],
        market_symbols=sorted(raw["symbol"].unique()),
        train_end=args.train_end,
        val_end=args.val_end,
    )
    features = features.sort_values(["symbol", "date"]).copy()
    features["target_end_date"] = features.groupby("symbol")["date"].shift(-horizon)

    target_col = f"target_return_{horizon}"
    eval_keys = load_eval_keys(Path(args.kronos_directions))
    feature_cols_all = [col for col in finlite_feature_columns() if col in features.columns]
    return_vol_cols = [col for col in RETURN_VOL_FEATURES if col in features.columns]
    if not feature_cols_all or not return_vol_cols:
        raise SystemExit("Missing FinLite or return/vol feature columns.")

    required = sorted(set(feature_cols_all + return_vol_cols + [target_col, "target_end_date"]))
    data = features.dropna(subset=required).copy()
    data = data.rename(columns={target_col: "target"})
    data = add_training_target(data, "target")

    train_end = pd.Timestamp(args.train_end)
    val_end = pd.Timestamp(args.val_end)
    train = data[(data["split"] == "train") & (data["target_end_date"] <= train_end)].copy()
    val = data[(data["split"] == "val") & (data["target_end_date"] <= val_end)].copy()
    train_val = data[
        data["split"].isin(["train", "val"]) & (data["target_end_date"] <= val_end)
    ].copy()
    if train.empty or val.empty or train_val.empty:
        raise SystemExit("Expected non-empty purged train/val/train_val splits.")

    eval_frame = eval_keys.merge(
        data,
        left_on=["symbol", "context_end"],
        right_on=["symbol", "date"],
        how="inner",
        suffixes=("", "_feature"),
    )
    if eval_frame.empty:
        raise SystemExit("No aligned evaluation rows found.")
    eval_frame["target_diff"] = eval_frame["target"] - eval_frame["true_return"]
    max_abs_diff = float(eval_frame["target_diff"].abs().max())

    return_vol_alpha = choose_alpha_by_val_rankic(
        train,
        val,
        return_vol_cols,
        "train_target",
        args.alphas,
        f"h{horizon}_finlite_return_vol_val",
        horizon,
        args.min_assets,
        args.long_short_fraction,
    )
    kline_alpha = choose_alpha_by_val_rankic(
        train,
        val,
        feature_cols_all,
        "train_target",
        args.alphas,
        f"h{horizon}_finlite_kline_v2_val",
        horizon,
        args.min_assets,
        args.long_short_fraction,
    )

    return_vol_model = fit_ridge(train_val, return_vol_cols, "train_target", return_vol_alpha)
    kline_model = fit_ridge(train_val, feature_cols_all, "train_target", kline_alpha)

    rv_train_val_pred = return_vol_model.predict(train_val[return_vol_cols])
    residual_train_val = train_val.copy()
    residual_train_val["residual_target"] = (
        residual_train_val["train_target"].to_numpy(dtype=float) - rv_train_val_pred
    )

    best_residual_alpha = args.alphas[0]
    best_residual_score = float("-inf")
    rv_val_model = fit_ridge(train, return_vol_cols, "train_target", return_vol_alpha)
    rv_val_pred = rv_val_model.predict(val[return_vol_cols])
    rv_train_pred = rv_val_model.predict(train[return_vol_cols])
    residual_train = train.copy()
    residual_train["residual_target"] = residual_train["train_target"].to_numpy(dtype=float) - rv_train_pred
    for alpha in args.alphas:
        residual_model = fit_ridge(residual_train, feature_cols_all, "residual_target", alpha)
        val_pred = rv_val_pred + residual_model.predict(val[feature_cols_all])
        val_frame = val.copy()
        val_frame["window_id"] = val_frame.groupby("date").ngroup()
        val_frame["context_start"] = pd.NaT
        val_frame["context_end"] = val_frame["date"]
        val_frame["target_start"] = pd.NaT
        val_frame["target_end"] = val_frame["target_end_date"]
        val_frame["true_return"] = val_frame["target"]
        directions = make_direction_frame(val_frame, val_pred, f"h{horizon}_finlite_residual_val", horizon)
        _, summary = rankic_tables(directions, args.min_assets, args.long_short_fraction)
        if summary.empty:
            continue
        score = float(summary.iloc[0]["mean_rank_ic"])
        if pd.notna(score) and score > best_residual_score:
            best_residual_alpha = alpha
            best_residual_score = score
    residual_model = fit_ridge(residual_train_val, feature_cols_all, "residual_target", best_residual_alpha)

    rv_pred = return_vol_model.predict(eval_frame[return_vol_cols])
    kline_pred = kline_model.predict(eval_frame[feature_cols_all])
    residual_pred = rv_pred + residual_model.predict(eval_frame[feature_cols_all])
    zero_pred = np.zeros(len(eval_frame), dtype=float)
    mean_pred = np.full(len(eval_frame), float(train_val["target"].mean()), dtype=float)

    directions = pd.concat(
        [
            make_direction_frame(eval_frame, zero_pred, "zero_return", horizon),
            make_direction_frame(eval_frame, mean_pred, "train_val_mean_return", horizon),
            make_direction_frame(eval_frame, rv_pred, f"h{horizon}_finlite_return_vol_ridge", horizon),
            make_direction_frame(eval_frame, kline_pred, f"h{horizon}_finlite_kline_v2_ridge", horizon),
            make_direction_frame(eval_frame, residual_pred, f"h{horizon}_finlite_kline_residual_ridge", horizon),
        ],
        ignore_index=True,
    )
    point_summary = summarize_point_metrics(directions)
    rankic_rows, rankic_summary = rankic_tables(
        directions,
        min_assets=args.min_assets,
        long_short_fraction=args.long_short_fraction,
    )

    diagnostics = pd.DataFrame(
        [
            {
                "horizon": horizon,
                "row_count": len(eval_frame),
                "asset_count": eval_frame["symbol"].nunique(),
                "window_count": eval_frame["target_end"].nunique(),
                "max_abs_target_diff_vs_kronos": max_abs_diff,
                "return_vol_alpha": return_vol_alpha,
                "kline_alpha": kline_alpha,
                "residual_alpha": best_residual_alpha,
                "train_rows": len(train),
                "val_rows": len(val),
                "train_val_rows": len(train_val),
            }
        ]
    )

    metrics_dir = PROJECT_ROOT / "results" / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    prefix = args.output_prefix
    directions_path = metrics_dir / f"{prefix}_directions.csv"
    point_summary_path = metrics_dir / f"{prefix}_summary.csv"
    rankic_path = metrics_dir / f"{prefix}_rankic.csv"
    rankic_summary_path = metrics_dir / f"{prefix}_rankic_summary.csv"
    diagnostics_path = metrics_dir / f"{prefix}_diagnostics.csv"
    directions.to_csv(directions_path, index=False)
    point_summary.to_csv(point_summary_path, index=False)
    rankic_rows.to_csv(rankic_path, index=False)
    rankic_summary.to_csv(rankic_summary_path, index=False)
    diagnostics.to_csv(diagnostics_path, index=False)

    print(diagnostics.to_string(index=False))
    print(point_summary.to_string(index=False))
    print(rankic_summary.to_string(index=False))
    print(f"Saved directions: {directions_path}")
    print(f"Saved RankIC summary: {rankic_summary_path}")


if __name__ == "__main__":
    main()
