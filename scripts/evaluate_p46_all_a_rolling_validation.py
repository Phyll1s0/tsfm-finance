from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(PROJECT_ROOT / ".cache" / "matplotlib"))

import numpy as np
import pandas as pd

SRC_ROOT = PROJECT_ROOT / "src"
SCRIPTS_ROOT = PROJECT_ROOT / "scripts"
for root in [SRC_ROOT, SCRIPTS_ROOT]:
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))

from tsfm_finance.data.features import build_financial_features, finlite_feature_columns

from train_p33_board_neutral_moe import (  # noqa: E402
    add_training_target,
    cap_rows,
    infer_board_group,
    load_selected_ohlcv,
    manifest_metadata,
    parse_sample_size,
    portfolio_by_date,
    rankic_by_date,
    summarize_availability,
)
from train_p45_risk_aware_ranker import (  # noqa: E402
    add_risk_features,
    fit_hgb,
    select_guarded_shrinkage,
    summarize_score,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="P46 rolling/purged validation for P45 risk-aware ranker.")
    parser.add_argument(
        "--data",
        default=str(PROJECT_ROOT / "data" / "processed" / "baostock_all_a_daily_ohlcv.csv"),
    )
    parser.add_argument(
        "--manifest",
        default=str(PROJECT_ROOT / "configs" / "baostock_all_a_universe.csv"),
    )
    parser.add_argument("--sample-size", default="1000")
    parser.add_argument("--horizons", type=int, nargs="+", default=[20, 30])
    parser.add_argument("--start-date", default="2016-01-01")
    parser.add_argument("--min-history-days", type=int, default=720)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--min-assets-per-date", type=int, default=20)
    parser.add_argument("--min-assets-per-board-date", type=int, default=8)
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--cost-bps", type=float, default=10.0)
    parser.add_argument("--max-train-rows", type=int, default=220_000)
    parser.add_argument("--hgb-max-iter", type=int, default=60)
    parser.add_argument("--hgb-learning-rate", type=float, default=0.03)
    parser.add_argument("--hgb-max-leaf-nodes", type=int, default=31)
    parser.add_argument("--hgb-l2", type=float, default=0.02)
    parser.add_argument("--low-liquidity-pct", type=float, default=0.20)
    parser.add_argument("--very-low-liquidity-pct", type=float, default=0.10)
    parser.add_argument("--low-price", type=float, default=3.0)
    parser.add_argument("--risk-weight-strength", type=float, default=0.75)
    parser.add_argument("--min-sample-weight", type=float, default=0.20)
    parser.add_argument("--guard-rankic-tolerance", type=float, default=0.005)
    parser.add_argument("--guard-net-tolerance", type=float, default=0.001)
    parser.add_argument("--embargo-calendar-multiplier", type=float, default=2.0)
    parser.add_argument("--max-windows", type=int, default=0, help="0 means all windows.")
    parser.add_argument(
        "--summary-output",
        default=str(PROJECT_ROOT / "results" / "metrics" / "p46_rolling_summary.csv"),
    )
    parser.add_argument(
        "--window-output",
        default=str(PROJECT_ROOT / "results" / "metrics" / "p46_rolling_by_window.csv"),
    )
    parser.add_argument(
        "--rankic-output",
        default=str(PROJECT_ROOT / "results" / "metrics" / "p46_rolling_rankic_by_date.csv"),
    )
    parser.add_argument(
        "--portfolio-output",
        default=str(PROJECT_ROOT / "results" / "metrics" / "p46_rolling_portfolio_by_date.csv"),
    )
    parser.add_argument(
        "--risk-output",
        default=str(PROJECT_ROOT / "results" / "metrics" / "p46_rolling_top_risk_by_date.csv"),
    )
    parser.add_argument(
        "--regime-output",
        default=str(PROJECT_ROOT / "results" / "metrics" / "p46_regime_breakdown.csv"),
    )
    parser.add_argument(
        "--report-output",
        default=str(PROJECT_ROOT / "results" / "metrics" / "p46_rolling_validation_report.md"),
    )
    return parser.parse_args()


def rolling_windows(max_windows: int = 0) -> list[dict[str, str]]:
    windows = [
        {"window_id": "w2021", "train_end": "2019-12-31", "val_end": "2020-12-31", "test_end": "2021-12-31"},
        {"window_id": "w2022", "train_end": "2020-12-31", "val_end": "2021-12-31", "test_end": "2022-12-31"},
        {"window_id": "w2023", "train_end": "2021-12-31", "val_end": "2022-12-31", "test_end": "2023-12-31"},
        {"window_id": "w2024", "train_end": "2022-12-31", "val_end": "2023-12-31", "test_end": "2024-12-31"},
        {"window_id": "w2025_2026", "train_end": "2023-12-31", "val_end": "2024-12-31", "test_end": "2026-06-03"},
    ]
    return windows if max_windows <= 0 else windows[:max_windows]


def max_drawdown(returns: pd.Series) -> float:
    if returns.empty:
        return float("nan")
    equity = (1.0 + returns.fillna(0.0)).cumprod()
    drawdown = equity / equity.cummax() - 1.0
    return float(drawdown.min())


def split_window(data: pd.DataFrame, horizon: int, spec: dict[str, str], args: argparse.Namespace) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    train_end = pd.Timestamp(spec["train_end"])
    val_end = pd.Timestamp(spec["val_end"])
    test_end = pd.Timestamp(spec["test_end"])
    embargo_days = int(np.ceil(horizon * args.embargo_calendar_multiplier))
    embargo = pd.Timedelta(days=embargo_days)
    train = data[data["date"] <= train_end - embargo].copy()
    val = data[(data["date"] > train_end + embargo) & (data["date"] <= val_end - embargo)].copy()
    test = data[(data["date"] > val_end + embargo) & (data["date"] <= test_end - embargo)].copy()
    stats = {
        "window_id": spec["window_id"],
        "horizon": horizon,
        "train_end": spec["train_end"],
        "val_end": spec["val_end"],
        "test_end": spec["test_end"],
        "embargo_days": embargo_days,
        "train_rows": len(train),
        "val_rows": len(val),
        "test_rows": len(test),
        "train_dates": train["date"].nunique(),
        "val_dates": val["date"].nunique(),
        "test_dates": test["date"].nunique(),
    }
    return train, val, test, stats


def add_regime_columns(test_eval: pd.DataFrame) -> pd.DataFrame:
    date_regime = (
        test_eval.groupby("date", as_index=False)
        .agg(
            market_return=("market_return", "mean"),
            market_vol=("market_realized_vol_20", "mean"),
            median_amount=("amount_proxy", "median"),
        )
        .sort_values("date")
    )
    vol_cut = date_regime["market_vol"].median()
    amount_cut = date_regime["median_amount"].median()
    date_regime["market_direction_regime"] = np.where(date_regime["market_return"] >= 0, "up_day", "down_day")
    date_regime["vol_regime"] = np.where(date_regime["market_vol"] >= vol_cut, "high_vol", "low_vol")
    date_regime["liquidity_regime"] = np.where(date_regime["median_amount"] >= amount_cut, "high_liquidity", "low_liquidity")
    return date_regime


def regime_breakdown(
    rankic: pd.DataFrame,
    portfolio: pd.DataFrame,
    date_regime: pd.DataFrame,
    sample_label: str,
    window_id: str,
    horizon: int,
) -> pd.DataFrame:
    rows: list[dict] = []
    for regime_col in ["market_direction_regime", "vol_regime", "liquidity_regime"]:
        merged_rankic = rankic.merge(date_regime[["date", regime_col]], on="date", how="left")
        merged_portfolio = portfolio.merge(date_regime[["date", regime_col]], on="date", how="left")
        for (model, bucket), r_group in merged_rankic.groupby(["model", regime_col], sort=True):
            p_group = merged_portfolio[(merged_portfolio["model"] == model) & (merged_portfolio[regime_col] == bucket)]
            rows.append(
                {
                    "sample_label": sample_label,
                    "window_id": window_id,
                    "horizon": horizon,
                    "model": model,
                    "regime_type": regime_col,
                    "regime": bucket,
                    "rankic_mean": float(r_group["rankic"].mean()) if not r_group.empty else np.nan,
                    "rankic_positive_rate": float((r_group["rankic"] > 0).mean()) if not r_group.empty else np.nan,
                    "mean_net_long_only_return": float(p_group["net_long_only_return"].mean()) if not p_group.empty else np.nan,
                    "mean_turnover": float(p_group["turnover"].mean()) if not p_group.empty else np.nan,
                    "dates": int(r_group["date"].nunique()) if not r_group.empty else 0,
                }
            )
    return pd.DataFrame(rows)


def write_report(summary: pd.DataFrame, by_window: pd.DataFrame, regime: pd.DataFrame, args: argparse.Namespace) -> None:
    path = Path(args.report_output)
    path.parent.mkdir(parents=True, exist_ok=True)
    best = summary.sort_values(["horizon", "board_neutral_rankic_mean"], ascending=[True, False]).groupby("horizon").head(1)
    lines = [
        "# P46 All-A Rolling / Purged Validation",
        "",
        "目的：验证 P45 risk-aware 模型是否只是当前 train/val/test 切分下的偶然强结果。",
        "",
        f"- sample_size: `{args.sample_size}`",
        f"- horizons: `{args.horizons}`",
        f"- embargo_calendar_multiplier: `{args.embargo_calendar_multiplier}`",
        "",
        "## Best By Horizon",
        "",
        best.to_markdown(index=False, floatfmt=".6f") if not best.empty else "No summary.",
        "",
        "## Rolling Summary",
        "",
        summary.to_markdown(index=False, floatfmt=".6f") if not summary.empty else "No summary.",
        "",
        "## By Window Preview",
        "",
        by_window.head(40).to_markdown(index=False, floatfmt=".6f") if not by_window.empty else "No window rows.",
        "",
        "## Regime Preview",
        "",
        regime.head(60).to_markdown(index=False, floatfmt=".6f") if not regime.empty else "No regime rows.",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def save_outputs(args: argparse.Namespace, summaries: list[dict], rankics: list[pd.DataFrame], portfolios: list[pd.DataFrame], risks: list[pd.DataFrame], regimes: list[pd.DataFrame]) -> None:
    by_window = pd.DataFrame(summaries)
    if by_window.empty:
        summary = pd.DataFrame()
    else:
        summary = (
            by_window.groupby(["sample_label", "horizon", "model"], as_index=False)
            .agg(
                windows=("window_id", "nunique"),
                raw_rankic_mean=("raw_rankic_mean", "mean"),
                board_neutral_rankic_mean=("board_neutral_rankic_mean", "mean"),
                mean_net_long_only_return=("mean_net_long_only_return", "mean"),
                mean_turnover=("mean_turnover", "mean"),
                max_drawdown=("max_drawdown", "mean"),
                top_mean_risk_score=("top_mean_risk_score", "mean"),
                top_low_liquidity_rate=("top_low_liquidity_rate", "mean"),
                top_low_price_rate=("top_low_price_rate", "mean"),
                top_st_like_rate=("top_st_like_rate", "mean"),
            )
        )
    summary.to_csv(args.summary_output, index=False)
    by_window.to_csv(args.window_output, index=False)
    if rankics:
        pd.concat(rankics, ignore_index=True).to_csv(args.rankic_output, index=False)
    if portfolios:
        pd.concat(portfolios, ignore_index=True).to_csv(args.portfolio_output, index=False)
    if risks:
        pd.concat(risks, ignore_index=True).to_csv(args.risk_output, index=False)
    regime = pd.concat(regimes, ignore_index=True) if regimes else pd.DataFrame()
    regime.to_csv(args.regime_output, index=False)
    write_report(summary, by_window, regime, args)


def main() -> None:
    args = parse_args()
    for output in [
        args.summary_output,
        args.window_output,
        args.rankic_output,
        args.portfolio_output,
        args.risk_output,
        args.regime_output,
        args.report_output,
    ]:
        Path(output).parent.mkdir(parents=True, exist_ok=True)

    data_path = Path(args.data)
    manifest_path = Path(args.manifest)
    availability = summarize_availability(data_path, args.start_date)
    eligible = availability[availability["row_count"] >= args.min_history_days].copy()
    manifest = pd.read_csv(manifest_path)
    metadata = manifest_metadata(manifest)
    eligible = eligible.merge(metadata, on="symbol", how="left")
    symbols = eligible["symbol"].sort_values().to_numpy()
    rng = np.random.default_rng(args.seed)
    rng.shuffle(symbols)
    sample_size = parse_sample_size(args.sample_size, len(symbols))
    selected_symbols = list(symbols[:sample_size])
    sample_label = "all" if sample_size == len(symbols) else str(sample_size)

    print(f"P46 sample {sample_label}: loading {len(selected_symbols)} symbols", flush=True)
    ohlcv = load_selected_ohlcv(data_path, set(selected_symbols), args.start_date)
    print(f"P46 sample {sample_label}: building features from {len(ohlcv)} OHLCV rows", flush=True)
    features = build_financial_features(
        ohlcv,
        horizons=args.horizons,
        market_symbols=selected_symbols,
        train_end="2099-12-31",
        val_end="2099-12-31",
    )
    features = features.merge(metadata[["symbol", "name"]], on="symbol", how="left", suffixes=("", "_manifest"))
    if "name_manifest" in features.columns:
        features["name"] = features["name"].fillna(features["name_manifest"])
        features = features.drop(columns=["name_manifest"])
    features["board_group"] = features["symbol"].map(infer_board_group)
    feature_cols = [column for column in finlite_feature_columns() if column in features.columns]
    features = features.dropna(subset=feature_cols).copy()
    features = add_risk_features(features, args)
    risk_cols = [
        "log_amount_proxy",
        "amount_pct_by_date",
        "low_liquidity_flag",
        "very_low_liquidity_flag",
        "low_price_flag",
        "st_like_flag",
        "high_vol_flag",
        "shock_flag",
        "risk_score",
    ]
    feature_cols_risk = feature_cols + [column for column in risk_cols if column in features.columns]

    summaries: list[dict] = []
    rankics: list[pd.DataFrame] = []
    portfolios: list[pd.DataFrame] = []
    risks: list[pd.DataFrame] = []
    regimes: list[pd.DataFrame] = []

    for spec in rolling_windows(args.max_windows):
        for horizon in args.horizons:
            print(f"P46 {spec['window_id']} h{horizon}: training", flush=True)
            target_col = f"target_return_{horizon}"
            data = features.dropna(subset=feature_cols_risk + [target_col]).copy()
            data = add_training_target(data, target_col, "cross_sectional_zscore")
            train, val, test, split_stats = split_window(data, horizon, spec, args)
            train = cap_rows(train, args.max_train_rows, args.seed + horizon)
            if train.empty or val.empty or test.empty:
                print(f"P46 {spec['window_id']} h{horizon}: empty split skipped {split_stats}", flush=True)
                continue

            global_model = fit_hgb(train, feature_cols, args, seed_offset=horizon)
            risk_model = fit_hgb(
                train,
                feature_cols_risk,
                args,
                seed_offset=horizon * 7,
                sample_weight=train["sample_weight_risk_aware"],
            )
            eval_cols = [
                "date",
                "symbol",
                "board_group",
                "target",
                "risk_score",
                "low_liquidity_flag",
                "very_low_liquidity_flag",
                "low_price_flag",
                "st_like_flag",
                "market_return",
                "market_realized_vol_20",
                "amount_proxy",
            ]
            val_eval = val[eval_cols].copy()
            test_eval = test[eval_cols].copy()
            val_eval["global_hgb_score"] = global_model.predict(val[feature_cols])
            val_eval["risk_weighted_hgb_score"] = risk_model.predict(val[feature_cols_risk])
            test_eval["global_hgb_score"] = global_model.predict(test[feature_cols])
            test_eval["risk_weighted_hgb_score"] = risk_model.predict(test[feature_cols_risk])
            guard_shrinkage, _ = select_guarded_shrinkage(
                val_eval,
                "risk_weighted_hgb_score",
                "global_hgb_score",
                args,
            )
            test_eval["risk_guarded_calibrated_score"] = test_eval["risk_weighted_hgb_score"] * (
                1.0 - guard_shrinkage * test_eval["risk_score"]
            )

            window_rankics: list[pd.DataFrame] = []
            window_portfolios: list[pd.DataFrame] = []
            for score_col, model_name in [
                ("global_hgb_score", "global_hgb"),
                ("risk_weighted_hgb_score", "risk_weighted_hgb"),
                ("risk_guarded_calibrated_score", "risk_guarded_calibrated"),
            ]:
                summary, rankic, _board_rankic, portfolio, top_risk = summarize_score(
                    test_eval,
                    score_col,
                    model_name,
                    sample_label,
                    horizon,
                    args,
                )
                summary.update(split_stats)
                summary["model"] = model_name
                summary["selected_guard_shrinkage"] = guard_shrinkage if model_name == "risk_guarded_calibrated" else np.nan
                summary["max_drawdown"] = max_drawdown(portfolio["net_long_only_return"]) if not portfolio.empty else np.nan
                summaries.append(summary)
                rankic["window_id"] = spec["window_id"]
                portfolio["window_id"] = spec["window_id"]
                top_risk["window_id"] = spec["window_id"]
                rankics.append(rankic)
                portfolios.append(portfolio)
                risks.append(top_risk)
                window_rankics.append(rankic)
                window_portfolios.append(portfolio)

            date_regime = add_regime_columns(test_eval)
            regimes.append(
                regime_breakdown(
                    pd.concat(window_rankics, ignore_index=True),
                    pd.concat(window_portfolios, ignore_index=True),
                    date_regime,
                    sample_label,
                    spec["window_id"],
                    horizon,
                )
            )
            save_outputs(args, summaries, rankics, portfolios, risks, regimes)
            print(f"P46 {spec['window_id']} h{horizon}: saved partial guard_shrinkage={guard_shrinkage:.2f}", flush=True)

    save_outputs(args, summaries, rankics, portfolios, risks, regimes)
    print(f"Saved summary: {args.summary_output}", flush=True)
    if summaries:
        print(pd.DataFrame(summaries).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
