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
SCRIPTS_ROOT = PROJECT_ROOT / "scripts"
for root in [SRC_ROOT, SCRIPTS_ROOT]:
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))

from tsfm_finance.data.features import build_financial_features, finlite_feature_columns

from evaluate_p30_all_a_scale_effect import (  # noqa: E402
    add_training_target,
    cap_rows,
    load_selected_ohlcv,
    manifest_metadata,
    parse_sample_size,
    portfolio_by_date,
    rankic_by_date,
    summarize_availability,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="P31 nonlinear residual ranker on the all-A scale pool.")
    parser.add_argument(
        "--data",
        default=str(PROJECT_ROOT / "data" / "processed" / "baostock_all_a_daily_ohlcv.csv"),
    )
    parser.add_argument(
        "--manifest",
        default=str(PROJECT_ROOT / "configs" / "baostock_all_a_universe.csv"),
    )
    parser.add_argument("--sample-size", default="1000")
    parser.add_argument("--horizons", type=int, nargs="+", default=[5, 20, 30])
    parser.add_argument("--start-date", default="2016-01-01")
    parser.add_argument("--train-end", default="2021-12-31")
    parser.add_argument("--val-end", default="2023-12-31")
    parser.add_argument("--min-history-days", type=int, default=720)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--target-transform", choices=["cross_sectional_zscore"], default="cross_sectional_zscore")
    parser.add_argument("--min-assets-per-date", type=int, default=20)
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--cost-bps", type=float, default=10.0)
    parser.add_argument("--max-train-rows", type=int, default=500_000)
    parser.add_argument("--max-val-fit-rows", type=int, default=250_000)
    parser.add_argument("--ridge-alphas", type=float, nargs="+", default=[0.1, 1.0, 10.0, 100.0])
    parser.add_argument("--hgb-max-iter", type=int, default=120)
    parser.add_argument("--hgb-learning-rate", type=float, default=0.035)
    parser.add_argument("--hgb-max-leaf-nodes", type=int, default=31)
    parser.add_argument("--hgb-l2", type=float, default=0.01)
    parser.add_argument("--shrinkages", type=float, nargs="+", default=[0.0, 0.25, 0.5, 0.75, 1.0])
    parser.add_argument(
        "--summary-output",
        default=str(PROJECT_ROOT / "results" / "metrics" / "p31_all_a_nonlinear_residual_summary.csv"),
    )
    parser.add_argument(
        "--rankic-output",
        default=str(PROJECT_ROOT / "results" / "metrics" / "p31_all_a_nonlinear_residual_rankic_by_date.csv"),
    )
    parser.add_argument(
        "--portfolio-output",
        default=str(PROJECT_ROOT / "results" / "metrics" / "p31_all_a_nonlinear_residual_portfolio_by_date.csv"),
    )
    parser.add_argument(
        "--report-output",
        default=str(PROJECT_ROOT / "results" / "metrics" / "p31_all_a_nonlinear_residual_report.md"),
    )
    return parser.parse_args()


def mean_rankic(frame: pd.DataFrame, score_col: str, min_assets: int) -> float:
    rankic = rankic_by_date(frame, score_col, min_assets=min_assets)
    if rankic.empty:
        return float("-inf")
    return float(rankic["rankic"].mean())


def summarize_model(
    frame: pd.DataFrame,
    score_col: str,
    model_name: str,
    sample_label: str,
    horizon: int,
    best_alpha: float | None,
    best_shrinkage: float | None,
    val_rankic: float | None,
    args: argparse.Namespace,
) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    rankic = rankic_by_date(frame, score_col, min_assets=args.min_assets_per_date)
    portfolio = portfolio_by_date(
        frame,
        score_col,
        top_k=args.top_k,
        cost_bps=args.cost_bps,
        min_assets=args.min_assets_per_date,
    )
    summary = {
        "sample_label": sample_label,
        "horizon": horizon,
        "model": model_name,
        "asset_count": int(frame["symbol"].nunique()),
        "test_rows": int(len(frame)),
        "test_dates": int(rankic["date"].nunique()) if not rankic.empty else 0,
        "best_alpha": best_alpha if best_alpha is not None else np.nan,
        "best_shrinkage": best_shrinkage if best_shrinkage is not None else np.nan,
        "val_rankic": val_rankic if val_rankic is not None else np.nan,
        "test_rankic_mean": float(rankic["rankic"].mean()) if not rankic.empty else np.nan,
        "test_rankic_positive_rate": float((rankic["rankic"] > 0).mean()) if not rankic.empty else np.nan,
        "mean_top_minus_bottom_return": float(portfolio["top_minus_bottom_return"].mean())
        if not portfolio.empty
        else np.nan,
        "mean_net_long_only_return": float(portfolio["net_long_only_return"].mean()) if not portfolio.empty else np.nan,
        "mean_turnover": float(portfolio["turnover"].mean()) if not portfolio.empty else np.nan,
    }
    rankic = rankic.assign(sample_label=sample_label, horizon=horizon, model=model_name)
    portfolio = portfolio.assign(sample_label=sample_label, horizon=horizon, model=model_name)
    return summary, rankic, portfolio


def fit_ridge(train: pd.DataFrame, val: pd.DataFrame, feature_cols: list[str], args: argparse.Namespace) -> tuple[object, float, float]:
    best_alpha = args.ridge_alphas[0]
    best_rankic = float("-inf")
    for alpha in args.ridge_alphas:
        model = make_pipeline(StandardScaler(), Ridge(alpha=alpha))
        model.fit(train[feature_cols], train["train_target"])
        val_eval = val[["date", "symbol", "target"]].copy()
        val_eval["score"] = model.predict(val[feature_cols])
        score = mean_rankic(val_eval, "score", args.min_assets_per_date)
        if score > best_rankic:
            best_alpha = alpha
            best_rankic = score
    model = make_pipeline(StandardScaler(), Ridge(alpha=best_alpha))
    model.fit(train[feature_cols], train["train_target"])
    return model, float(best_alpha), float(best_rankic)


def fit_hgb(x: pd.DataFrame, y: pd.Series, args: argparse.Namespace) -> HistGradientBoostingRegressor:
    model = HistGradientBoostingRegressor(
        max_iter=args.hgb_max_iter,
        learning_rate=args.hgb_learning_rate,
        max_leaf_nodes=args.hgb_max_leaf_nodes,
        l2_regularization=args.hgb_l2,
        random_state=args.seed,
        early_stopping=False,
    )
    model.fit(x, y)
    return model


def write_report(summary: pd.DataFrame, args: argparse.Namespace) -> None:
    path = Path(args.report_output)
    path.parent.mkdir(parents=True, exist_ok=True)
    pivot = summary.pivot_table(index=["horizon", "model"], values="test_rankic_mean", aggfunc="mean").reset_index()
    best = summary.sort_values(["horizon", "test_rankic_mean"], ascending=[True, False]).groupby("horizon").head(1)
    lines = [
        "# P31 All-A Nonlinear Residual Ranker",
        "",
        "目的：在 P30 规模效应证明有效的大池上，训练低容量非线性 residual adapter，检验 K线 regime 非线性是否能超过 Ridge。",
        "",
        f"- sample_size: `{args.sample_size}`",
        f"- target_transform: `{args.target_transform}`",
        f"- max_train_rows: `{args.max_train_rows}`",
        f"- HGB: max_iter={args.hgb_max_iter}, lr={args.hgb_learning_rate}, leaves={args.hgb_max_leaf_nodes}",
        "",
        "## Best By Horizon",
        "",
        best[
            [
                "horizon",
                "model",
                "test_rankic_mean",
                "test_rankic_positive_rate",
                "mean_top_minus_bottom_return",
                "mean_net_long_only_return",
            ]
        ].to_markdown(index=False, floatfmt=".6f"),
        "",
        "## RankIC Summary",
        "",
        pivot.to_markdown(index=False, floatfmt=".6f"),
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    data_path = Path(args.data)
    manifest_path = Path(args.manifest)
    availability = summarize_availability(data_path, args.start_date)
    eligible = availability[availability["row_count"] >= args.min_history_days].copy()
    manifest = pd.read_csv(manifest_path)
    eligible = eligible.merge(manifest_metadata(manifest), on="symbol", how="left")
    if eligible.empty:
        raise SystemExit("No eligible symbols.")

    rng = np.random.default_rng(args.seed)
    symbols = eligible["symbol"].sort_values().to_numpy()
    rng.shuffle(symbols)
    sample_size = parse_sample_size(args.sample_size, len(symbols))
    selected_symbols = list(symbols[:sample_size])
    sample_label = "all" if sample_size == len(symbols) else str(sample_size)

    print(f"P31 sample {sample_label}: loading {len(selected_symbols)} symbols", flush=True)
    ohlcv = load_selected_ohlcv(data_path, set(selected_symbols), args.start_date)
    print(f"P31 sample {sample_label}: building features from {len(ohlcv)} OHLCV rows", flush=True)
    features = build_financial_features(
        ohlcv,
        horizons=args.horizons,
        market_symbols=selected_symbols,
        train_end=args.train_end,
        val_end=args.val_end,
    )
    feature_cols = [column for column in finlite_feature_columns() if column in features.columns]
    features = features.dropna(subset=feature_cols).copy()

    summary_rows: list[dict] = []
    rankic_frames: list[pd.DataFrame] = []
    portfolio_frames: list[pd.DataFrame] = []
    for horizon in args.horizons:
        print(f"P31 h{horizon}: training", flush=True)
        target_col = f"target_return_{horizon}"
        data = features.dropna(subset=feature_cols + [target_col]).copy()
        data = add_training_target(data, target_col, args.target_transform)
        train_full = data[data["split"] == "train"].copy()
        val_full = data[data["split"] == "val"].copy()
        test = data[data["split"] == "test"].copy()
        train = cap_rows(train_full, args.max_train_rows, args.seed + horizon)
        val_fit = cap_rows(val_full, args.max_val_fit_rows, args.seed + 1000 + horizon)
        if train.empty or val_full.empty or test.empty:
            print(f"P31 h{horizon}: empty split, skipped", flush=True)
            continue

        ridge, best_alpha, ridge_val_rankic = fit_ridge(train, val_full, feature_cols, args)
        hgb_direct = fit_hgb(train[feature_cols], train["train_target"], args)
        ridge_train_pred = ridge.predict(train[feature_cols])
        residual_model = fit_hgb(train[feature_cols], train["train_target"].to_numpy() - ridge_train_pred, args)

        val_eval = val_full[["date", "symbol", "target"]].copy()
        val_eval["ridge_score"] = ridge.predict(val_full[feature_cols])
        val_eval["hgb_direct_score"] = hgb_direct.predict(val_full[feature_cols])
        val_residual = residual_model.predict(val_full[feature_cols])
        best_shrink = args.shrinkages[0]
        best_resid_val = float("-inf")
        for shrink in args.shrinkages:
            val_eval["residual_score"] = val_eval["ridge_score"] + shrink * val_residual
            score = mean_rankic(val_eval, "residual_score", args.min_assets_per_date)
            if score > best_resid_val:
                best_resid_val = score
                best_shrink = float(shrink)
        hgb_val_rankic = mean_rankic(val_eval, "hgb_direct_score", args.min_assets_per_date)

        test_eval = test[["date", "symbol", "target"]].copy()
        test_eval["ridge_score"] = ridge.predict(test[feature_cols])
        test_eval["hgb_direct_score"] = hgb_direct.predict(test[feature_cols])
        test_eval["ridge_hgb_residual_score"] = test_eval["ridge_score"] + best_shrink * residual_model.predict(
            test[feature_cols]
        )
        for score_col, model_name, val_score, shrink in [
            ("ridge_score", "ridge", ridge_val_rankic, None),
            ("hgb_direct_score", "hgb_direct", hgb_val_rankic, None),
            ("ridge_hgb_residual_score", "ridge_hgb_residual", best_resid_val, best_shrink),
        ]:
            summary, rankic, portfolio = summarize_model(
                test_eval,
                score_col,
                model_name,
                sample_label,
                horizon,
                best_alpha if model_name != "hgb_direct" else None,
                shrink,
                val_score,
                args,
            )
            summary_rows.append(summary)
            rankic_frames.append(rankic)
            portfolio_frames.append(portfolio)

        summary_df = pd.DataFrame(summary_rows)
        Path(args.summary_output).parent.mkdir(parents=True, exist_ok=True)
        summary_df.to_csv(args.summary_output, index=False)
        pd.concat(rankic_frames, ignore_index=True).to_csv(args.rankic_output, index=False)
        pd.concat(portfolio_frames, ignore_index=True).to_csv(args.portfolio_output, index=False)
        write_report(summary_df, args)
        print(f"P31 h{horizon}: saved partial outputs", flush=True)

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(args.summary_output, index=False)
    pd.concat(rankic_frames, ignore_index=True).to_csv(args.rankic_output, index=False)
    pd.concat(portfolio_frames, ignore_index=True).to_csv(args.portfolio_output, index=False)
    write_report(summary_df, args)
    print(f"Saved summary: {args.summary_output}", flush=True)
    print(summary_df.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
