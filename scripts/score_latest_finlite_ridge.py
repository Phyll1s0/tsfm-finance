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
from tsfm_finance.data.universe import merge_symbol_lists, select_symbols_from_manifest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Score the latest cross section with a lightweight FinLite Ridge reranker."
    )
    parser.add_argument(
        "--data",
        default=str(PROJECT_ROOT / "data" / "processed" / "yfinance_personal_watchlist_daily_ohlcv.csv"),
    )
    parser.add_argument("--symbols", nargs="+", default=None)
    parser.add_argument("--symbols-file", default=None)
    parser.add_argument("--universe", nargs="+", default=["personal_watchlist"])
    parser.add_argument("--region", nargs="+", default=None)
    parser.add_argument("--theme", nargs="+", default=None)
    parser.add_argument("--horizon", type=int, default=1)
    parser.add_argument(
        "--target-transform",
        choices=["raw", "cross_sectional_demean", "cross_sectional_zscore"],
        default="cross_sectional_demean",
    )
    parser.add_argument("--alphas", type=float, nargs="+", default=[0.01, 0.1, 1.0, 10.0, 100.0])
    parser.add_argument("--train-end", default="2021-12-31")
    parser.add_argument("--val-end", default="2023-12-31")
    parser.add_argument("--as-of-date", default=None)
    parser.add_argument("--allow-stale-days", type=int, default=0)
    parser.add_argument("--top-k", type=int, default=12)
    parser.add_argument(
        "--output",
        default=str(PROJECT_ROOT / "results" / "scores" / "finlite_ridge_latest_scores.csv"),
    )
    return parser.parse_args()


def resolve_symbols(args: argparse.Namespace) -> list[str] | None:
    manifest_symbols: list[str] | None = None
    if args.symbols_file or args.universe or args.region or args.theme:
        manifest_symbols = select_symbols_from_manifest(
            path=args.symbols_file,
            baskets=args.universe,
            regions=args.region,
            themes=args.theme,
        )
    return merge_symbol_lists(manifest_symbols, args.symbols) or None


def load_manifest_info(path: str | None) -> pd.DataFrame:
    manifest_path = Path(path) if path else PROJECT_ROOT / "configs" / "stock_universes.csv"
    if not manifest_path.exists():
        return pd.DataFrame(columns=["symbol", "name", "region", "theme"])
    manifest = pd.read_csv(manifest_path)
    keep = [col for col in ["symbol", "name", "region", "theme"] if col in manifest.columns]
    return manifest[keep].drop_duplicates("symbol")


def add_training_target(data: pd.DataFrame, target_col: str, transform: str) -> pd.DataFrame:
    data = data.copy()
    if transform == "raw":
        data["train_target"] = data[target_col]
        return data

    grouped = data.groupby("date")[target_col]
    center = grouped.transform("mean")
    if transform == "cross_sectional_demean":
        data["train_target"] = data[target_col] - center
        return data

    scale = grouped.transform(lambda values: values.std(ddof=0)).replace(0, np.nan)
    data["train_target"] = ((data[target_col] - center) / scale).fillna(0.0)
    return data


def select_latest_rows(
    features: pd.DataFrame,
    feature_cols: list[str],
    as_of: pd.Timestamp,
    allow_stale_days: int,
) -> pd.DataFrame:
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
        raise ValueError("No latest rows available for scoring.")
    return pd.DataFrame(rows).reset_index(drop=True)


def choose_alpha(train: pd.DataFrame, val: pd.DataFrame, feature_cols: list[str], alphas: list[float]) -> float:
    if val.empty:
        return alphas[-1]
    scores: list[tuple[float, float]] = []
    for alpha in alphas:
        model = make_pipeline(StandardScaler(), Ridge(alpha=alpha))
        model.fit(train[feature_cols], train["train_target"])
        pred = model.predict(val[feature_cols])
        scores.append((alpha, float(np.mean(np.abs(val["train_target"].to_numpy(dtype=float) - pred)))))
    return min(scores, key=lambda item: item[1])[0]


def add_rank_scores(scored: pd.DataFrame) -> pd.DataFrame:
    scored = scored.copy()
    scored["rank"] = scored["pred_relative_return_score"].rank(ascending=False, method="min").astype(int)
    denom = max(len(scored) - 1, 1)
    scored["percentile"] = 1.0 - (scored["rank"] - 1.0) / denom
    top_cut = max(1, int(np.ceil(len(scored) * 0.2)))
    bottom_cut = max(1, int(np.ceil(len(scored) * 0.2)))
    scored["signal_bucket"] = "neutral_watchlist"
    scored.loc[scored["rank"] <= top_cut, "signal_bucket"] = "top_relative_strength_watchlist"
    scored.loc[scored["rank"] > len(scored) - bottom_cut, "signal_bucket"] = "bottom_relative_strength_watchlist"
    return scored.sort_values(["rank", "symbol"]).reset_index(drop=True)


def main() -> None:
    args = parse_args()
    symbols = resolve_symbols(args)
    ohlcv = pd.read_csv(args.data)
    ohlcv["date"] = pd.to_datetime(ohlcv["date"])
    for column in ["open", "high", "low", "close", "volume"]:
        if column in ohlcv.columns:
            ohlcv[column] = pd.to_numeric(ohlcv[column], errors="coerce")
    ohlcv = ohlcv.dropna(subset=["open", "high", "low", "close"]).copy()
    as_of = pd.Timestamp(args.as_of_date) if args.as_of_date else pd.Timestamp(ohlcv["date"].max())
    ohlcv = ohlcv[ohlcv["date"] <= as_of].copy()
    if symbols is not None:
        ohlcv = ohlcv[ohlcv["symbol"].isin(symbols)].copy()
    if ohlcv.empty:
        raise SystemExit("No OHLCV rows left after applying symbol filters.")

    horizons = sorted({1, 5, 20, args.horizon})
    features = build_financial_features(
        ohlcv,
        horizons=horizons,
        market_symbols=symbols,
        train_end=args.train_end,
        val_end=args.val_end,
    )
    target_col = f"target_return_{args.horizon}"
    feature_cols = [col for col in finlite_feature_columns() if col in features.columns]
    fit_data = features.dropna(subset=feature_cols + [target_col]).copy()
    fit_data = add_training_target(fit_data, target_col, args.target_transform)
    train = fit_data[fit_data["split"] == "train"].copy()
    val = fit_data[fit_data["split"] == "val"].copy()
    if train.empty:
        raise SystemExit("No train rows available.")
    best_alpha = choose_alpha(train, val, feature_cols, args.alphas)

    final_model = make_pipeline(StandardScaler(), Ridge(alpha=best_alpha))
    final_model.fit(fit_data[feature_cols], fit_data["train_target"])

    latest = select_latest_rows(features, feature_cols, as_of, args.allow_stale_days)
    pred = final_model.predict(latest[feature_cols])
    scored = latest[["symbol", "date", "close", "volume"]].copy()
    scored = scored.rename(columns={"date": "as_of_date"})
    scored["as_of_date"] = pd.to_datetime(scored["as_of_date"]).dt.date.astype(str)
    scored["horizon"] = args.horizon
    scored["alpha"] = best_alpha
    scored["pred_relative_return_score"] = pred
    scored = add_rank_scores(scored)

    manifest_info = load_manifest_info(args.symbols_file)
    if not manifest_info.empty:
        scored = scored.merge(manifest_info, on="symbol", how="left")
        front = [
            col
            for col in ["rank", "symbol", "name", "region", "theme", "as_of_date", "close"]
            if col in scored.columns
        ]
        scored = scored[front + [col for col in scored.columns if col not in front]]

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    scored.to_csv(output_path, index=False)

    show_cols = [
        col
        for col in [
            "rank",
            "symbol",
            "name",
            "theme",
            "as_of_date",
            "close",
            "pred_relative_return_score",
            "percentile",
            "signal_bucket",
        ]
        if col in scored.columns
    ]
    print(f"As-of date requested: {as_of.date().isoformat()}")
    print(f"Horizon: {args.horizon} trading day(s)")
    print(f"Best alpha: {best_alpha}")
    print(f"Scored assets: {len(scored)}")
    print(f"Saved scores: {output_path}")
    print("\nTop watchlist:")
    print(scored.head(args.top_k)[show_cols].to_string(index=False))
    print("\nBottom watchlist:")
    print(scored.tail(args.top_k)[show_cols].to_string(index=False))
    print("\nInterpretation: research ranking only, not investment advice.")


if __name__ == "__main__":
    main()
