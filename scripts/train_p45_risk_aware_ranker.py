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
    rankic_board_neutral,
    rankic_within_board,
    summarize_availability,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="P45 risk-aware all-A ranker.")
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
    parser.add_argument("--min-assets-per-date", type=int, default=20)
    parser.add_argument("--min-assets-per-board-date", type=int, default=8)
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--cost-bps", type=float, default=10.0)
    parser.add_argument("--max-train-rows", type=int, default=320_000)
    parser.add_argument("--hgb-max-iter", type=int, default=70)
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
    parser.add_argument(
        "--summary-output",
        default=str(PROJECT_ROOT / "results" / "metrics" / "p45_risk_aware_summary.csv"),
    )
    parser.add_argument(
        "--rankic-output",
        default=str(PROJECT_ROOT / "results" / "metrics" / "p45_risk_aware_rankic_by_date.csv"),
    )
    parser.add_argument(
        "--board-rankic-output",
        default=str(PROJECT_ROOT / "results" / "metrics" / "p45_risk_aware_rankic_by_board_date.csv"),
    )
    parser.add_argument(
        "--portfolio-output",
        default=str(PROJECT_ROOT / "results" / "metrics" / "p45_risk_aware_portfolio_by_date.csv"),
    )
    parser.add_argument(
        "--risk-audit-output",
        default=str(PROJECT_ROOT / "results" / "metrics" / "p45_risk_aware_top_risk_audit.csv"),
    )
    parser.add_argument(
        "--calibration-output",
        default=str(PROJECT_ROOT / "results" / "metrics" / "p45_turnover_calibration.csv"),
    )
    parser.add_argument(
        "--report-output",
        default=str(PROJECT_ROOT / "results" / "metrics" / "p45_risk_aware_report.md"),
    )
    return parser.parse_args()


def st_like(name: object) -> bool:
    text = "" if pd.isna(name) else str(name).upper()
    return "ST" in text or "退" in text


def fit_hgb(
    frame: pd.DataFrame,
    feature_cols: list[str],
    args: argparse.Namespace,
    seed_offset: int = 0,
    sample_weight: pd.Series | None = None,
) -> HistGradientBoostingRegressor:
    model = HistGradientBoostingRegressor(
        max_iter=args.hgb_max_iter,
        learning_rate=args.hgb_learning_rate,
        max_leaf_nodes=args.hgb_max_leaf_nodes,
        l2_regularization=args.hgb_l2,
        early_stopping=False,
        random_state=args.seed + seed_offset,
    )
    model.fit(frame[feature_cols], frame["train_target"], sample_weight=sample_weight)
    return model


def normalize(values: pd.Series, higher_is_better: bool = True) -> pd.Series:
    if values.notna().sum() <= 1:
        return pd.Series(np.zeros(len(values)), index=values.index, dtype=float)
    lo = values.quantile(0.05)
    hi = values.quantile(0.95)
    denom = hi - lo
    if not np.isfinite(denom) or abs(denom) < 1e-12:
        out = pd.Series(np.zeros(len(values)), index=values.index, dtype=float)
    else:
        out = (values.clip(lo, hi) - lo) / denom
    if not higher_is_better:
        out = 1.0 - out
    return out.fillna(0.0)


def add_risk_features(frame: pd.DataFrame, args: argparse.Namespace) -> pd.DataFrame:
    out = frame.copy()
    out["amount_proxy"] = pd.to_numeric(out["close"], errors="coerce") * pd.to_numeric(out["volume"], errors="coerce")
    out["log_amount_proxy"] = np.log1p(out["amount_proxy"].clip(lower=0))
    out["amount_pct_by_date"] = out.groupby("date")["amount_proxy"].rank(pct=True, method="average")
    out["low_liquidity_flag"] = (out["amount_pct_by_date"] <= args.low_liquidity_pct).astype(float)
    out["very_low_liquidity_flag"] = (out["amount_pct_by_date"] <= args.very_low_liquidity_pct).astype(float)
    out["low_price_flag"] = (pd.to_numeric(out["close"], errors="coerce") < args.low_price).astype(float)
    out["st_like_flag"] = out["name"].map(st_like).astype(float) if "name" in out.columns else 0.0
    out["high_vol_flag"] = (out["kline_atr_z_60"].fillna(0.0).abs() >= 1.50).astype(float)
    shock_cols = [
        column
        for column in ["kline_range_shock_regime", "kline_volume_shock_regime", "kline_gap_shock_regime"]
        if column in out.columns
    ]
    shock = out[shock_cols].abs().max(axis=1).fillna(0.0) if shock_cols else pd.Series(0.0, index=out.index)
    out["shock_flag"] = (shock >= 1.0).astype(float)
    out["risk_score"] = (
        0.35 * (1.0 - out["amount_pct_by_date"].fillna(0.5))
        + 0.25 * out["low_price_flag"]
        + 0.25 * out["st_like_flag"]
        + 0.10 * out["high_vol_flag"]
        + 0.05 * out["shock_flag"]
    ).clip(0.0, 1.0)
    out["sample_weight_risk_aware"] = (
        1.0 - args.risk_weight_strength * out["risk_score"]
    ).clip(args.min_sample_weight, 1.0)
    return out


def top_risk_by_date(frame: pd.DataFrame, score_col: str, model_name: str, sample_label: str, horizon: int, args: argparse.Namespace) -> pd.DataFrame:
    rows: list[dict] = []
    previous_top: set[str] | None = None
    for current_date, group in frame.groupby("date", sort=True):
        group = group[["symbol", score_col, "risk_score", "low_liquidity_flag", "very_low_liquidity_flag", "low_price_flag", "st_like_flag"]].replace(
            [np.inf, -np.inf], np.nan
        ).dropna()
        if len(group) < args.min_assets_per_date:
            continue
        dynamic_k = min(args.top_k, max(1, len(group) // 10))
        top = group.sort_values([score_col, "symbol"], ascending=[False, True]).head(dynamic_k)
        top_symbols = set(top["symbol"])
        turnover = 1.0 if previous_top is None else 1.0 - (len(top_symbols & previous_top) / max(len(top_symbols), 1))
        previous_top = top_symbols
        rows.append(
            {
                "sample_label": sample_label,
                "horizon": horizon,
                "model": model_name,
                "date": current_date,
                "top_k": dynamic_k,
                "top_mean_risk_score": float(top["risk_score"].mean()),
                "top_low_liquidity_rate": float(top["low_liquidity_flag"].mean()),
                "top_very_low_liquidity_rate": float(top["very_low_liquidity_flag"].mean()),
                "top_low_price_rate": float(top["low_price_flag"].mean()),
                "top_st_like_rate": float(top["st_like_flag"].mean()),
                "turnover": float(turnover),
            }
        )
    return pd.DataFrame(rows)


def validation_metrics(frame: pd.DataFrame, score_col: str, args: argparse.Namespace) -> dict[str, float]:
    rankic = rankic_by_date(frame, score_col, min_assets=args.min_assets_per_date)
    portfolio = portfolio_by_date(
        frame,
        score_col,
        top_k=args.top_k,
        cost_bps=args.cost_bps,
        min_assets=args.min_assets_per_date,
    )
    risk = top_risk_by_date(frame, score_col, "candidate", "val", 0, args)
    return {
        "rankic_mean": float(rankic["rankic"].mean()) if not rankic.empty else np.nan,
        "mean_net_long_only_return": float(portfolio["net_long_only_return"].mean()) if not portfolio.empty else np.nan,
        "mean_top_minus_bottom_return": float(portfolio["top_minus_bottom_return"].mean()) if not portfolio.empty else np.nan,
        "mean_turnover": float(portfolio["turnover"].mean()) if not portfolio.empty else np.nan,
        "top_mean_risk_score": float(risk["top_mean_risk_score"].mean()) if not risk.empty else np.nan,
    }


def select_shrinkage(val_eval: pd.DataFrame, base_score_col: str, args: argparse.Namespace) -> tuple[float, pd.DataFrame]:
    rows: list[dict] = []
    for shrinkage in [0.0, 0.10, 0.20, 0.35, 0.50, 0.70]:
        candidate_col = f"candidate_shrink_{str(shrinkage).replace('.', 'p')}"
        val_eval[candidate_col] = val_eval[base_score_col] * (1.0 - shrinkage * val_eval["risk_score"])
        metrics = validation_metrics(val_eval, candidate_col, args)
        rows.append({"shrinkage": shrinkage, **metrics})
    table = pd.DataFrame(rows)
    table["rankic_score"] = normalize(table["rankic_mean"], True)
    table["net_score"] = normalize(table["mean_net_long_only_return"], True)
    table["spread_score"] = normalize(table["mean_top_minus_bottom_return"], True)
    table["turnover_score"] = normalize(table["mean_turnover"], False)
    table["risk_score_inv"] = normalize(table["top_mean_risk_score"], False)
    table["selection_score"] = (
        0.40 * table["rankic_score"]
        + 0.25 * table["net_score"]
        + 0.10 * table["spread_score"]
        + 0.10 * table["turnover_score"]
        + 0.15 * table["risk_score_inv"]
    )
    best = table.sort_values("selection_score", ascending=False).iloc[0]
    table.insert(0, "selection_mode", "cost_aware")
    return float(best["shrinkage"]), table


def select_guarded_shrinkage(
    val_eval: pd.DataFrame,
    base_score_col: str,
    guard_score_col: str,
    args: argparse.Namespace,
) -> tuple[float, pd.DataFrame]:
    guard = validation_metrics(val_eval, guard_score_col, args)
    rows: list[dict] = []
    for shrinkage in [0.0, 0.10, 0.20, 0.35, 0.50, 0.70, 0.90]:
        candidate_col = f"candidate_guard_{str(shrinkage).replace('.', 'p')}"
        val_eval[candidate_col] = val_eval[base_score_col] * (1.0 - shrinkage * val_eval["risk_score"])
        metrics = validation_metrics(val_eval, candidate_col, args)
        rows.append({"shrinkage": shrinkage, **metrics})
    table = pd.DataFrame(rows)
    rankic_floor = guard["rankic_mean"] - args.guard_rankic_tolerance
    net_floor = guard["mean_net_long_only_return"] - args.guard_net_tolerance
    table["passes_guard"] = (table["rankic_mean"] >= rankic_floor) & (table["mean_net_long_only_return"] >= net_floor)
    eligible = table[table["passes_guard"]].copy()
    if eligible.empty:
        eligible = table.copy()
    best = eligible.sort_values(
        ["top_mean_risk_score", "mean_turnover", "rankic_mean", "mean_net_long_only_return"],
        ascending=[True, True, False, False],
    ).iloc[0]
    table["guard_rankic_floor"] = rankic_floor
    table["guard_net_floor"] = net_floor
    table.insert(0, "selection_mode", "risk_guarded")
    return float(best["shrinkage"]), table


def summarize_score(
    frame: pd.DataFrame,
    score_col: str,
    model_name: str,
    sample_label: str,
    horizon: int,
    args: argparse.Namespace,
) -> tuple[dict, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    raw_rankic = rankic_by_date(frame, score_col, min_assets=args.min_assets_per_date)
    neutral_rankic = rankic_board_neutral(frame, score_col, args)
    board_rankic = rankic_within_board(frame, score_col, args)
    portfolio = portfolio_by_date(
        frame,
        score_col,
        top_k=args.top_k,
        cost_bps=args.cost_bps,
        min_assets=args.min_assets_per_date,
    )
    top_risk = top_risk_by_date(frame, score_col, model_name, sample_label, horizon, args)
    raw_rankic = raw_rankic.assign(sample_label=sample_label, horizon=horizon, model=model_name, metric="raw_rankic")
    neutral_rankic = neutral_rankic.assign(
        sample_label=sample_label,
        horizon=horizon,
        model=model_name,
        metric="board_neutral_rankic",
    )
    rankic = pd.concat([raw_rankic, neutral_rankic], ignore_index=True)
    board_rankic = board_rankic.assign(sample_label=sample_label, horizon=horizon, model=model_name)
    portfolio = portfolio.assign(sample_label=sample_label, horizon=horizon, model=model_name)
    summary = {
        "sample_label": sample_label,
        "horizon": horizon,
        "model": model_name,
        "asset_count": int(frame["symbol"].nunique()),
        "test_dates": int(raw_rankic["date"].nunique()) if not raw_rankic.empty else 0,
        "raw_rankic_mean": float(raw_rankic["rankic"].mean()) if not raw_rankic.empty else np.nan,
        "raw_positive_rate": float((raw_rankic["rankic"] > 0).mean()) if not raw_rankic.empty else np.nan,
        "board_neutral_rankic_mean": float(neutral_rankic["rankic"].mean()) if not neutral_rankic.empty else np.nan,
        "board_neutral_positive_rate": float((neutral_rankic["rankic"] > 0).mean()) if not neutral_rankic.empty else np.nan,
        "within_board_rankic_mean": float(board_rankic["rankic"].mean()) if not board_rankic.empty else np.nan,
        "within_board_positive_rate": float((board_rankic["rankic"] > 0).mean()) if not board_rankic.empty else np.nan,
        "mean_top_minus_bottom_return": float(portfolio["top_minus_bottom_return"].mean()) if not portfolio.empty else np.nan,
        "mean_net_long_only_return": float(portfolio["net_long_only_return"].mean()) if not portfolio.empty else np.nan,
        "mean_turnover": float(portfolio["turnover"].mean()) if not portfolio.empty else np.nan,
        "top_mean_risk_score": float(top_risk["top_mean_risk_score"].mean()) if not top_risk.empty else np.nan,
        "top_low_liquidity_rate": float(top_risk["top_low_liquidity_rate"].mean()) if not top_risk.empty else np.nan,
        "top_low_price_rate": float(top_risk["top_low_price_rate"].mean()) if not top_risk.empty else np.nan,
        "top_st_like_rate": float(top_risk["top_st_like_rate"].mean()) if not top_risk.empty else np.nan,
    }
    return summary, rankic, board_rankic, portfolio, top_risk


def write_report(summary: pd.DataFrame, calibration: pd.DataFrame, args: argparse.Namespace) -> None:
    path = Path(args.report_output)
    path.parent.mkdir(parents=True, exist_ok=True)
    best = summary.sort_values(["horizon", "board_neutral_rankic_mean"], ascending=[True, False]).groupby("horizon").head(1)
    safest = summary.sort_values(["horizon", "top_mean_risk_score"], ascending=[True, True]).groupby("horizon").head(1)
    lines = [
        "# P45 Risk-aware Ranker",
        "",
        "目的：把 P35 的事后可交易性过滤前移进训练和分数校准，降低高风险股票被打高分的问题。",
        "",
        "风险特征：amount percentile、low liquidity、low price、static ST/name risk、ATR volatility flag、K-line shock flag。",
        "",
        "严谨性限制：ST/name risk 目前来自当前 manifest 名称，是静态 proxy，不能完全代表历史 ST 状态。",
        "",
        "## Best Board-neutral RankIC",
        "",
        best[
            [
                "horizon",
                "model",
                "raw_rankic_mean",
                "board_neutral_rankic_mean",
                "mean_net_long_only_return",
                "mean_turnover",
                "top_mean_risk_score",
            ]
        ].to_markdown(index=False, floatfmt=".6f")
        if not best.empty
        else "No summary.",
        "",
        "## Lowest Top Risk",
        "",
        safest[
            [
                "horizon",
                "model",
                "raw_rankic_mean",
                "board_neutral_rankic_mean",
                "mean_net_long_only_return",
                "mean_turnover",
                "top_mean_risk_score",
                "top_low_liquidity_rate",
                "top_low_price_rate",
                "top_st_like_rate",
            ]
        ].to_markdown(index=False, floatfmt=".6f")
        if not safest.empty
        else "No summary.",
        "",
        "## Full Summary",
        "",
        summary[
            [
                "horizon",
                "model",
                "raw_rankic_mean",
                "board_neutral_rankic_mean",
                "mean_net_long_only_return",
                "mean_turnover",
                "top_mean_risk_score",
                "top_low_liquidity_rate",
                "top_low_price_rate",
                "top_st_like_rate",
            ]
        ].sort_values(["horizon", "model"]).to_markdown(index=False, floatfmt=".6f")
        if not summary.empty
        else "No summary.",
        "",
        "## Calibration",
        "",
        calibration.to_markdown(index=False, floatfmt=".6f") if not calibration.empty else "No calibration.",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def save_outputs(
    args: argparse.Namespace,
    summary_rows: list[dict],
    rankic_frames: list[pd.DataFrame],
    board_rankic_frames: list[pd.DataFrame],
    portfolio_frames: list[pd.DataFrame],
    risk_frames: list[pd.DataFrame],
    calibration_frames: list[pd.DataFrame],
) -> None:
    summary = pd.DataFrame(summary_rows)
    calibration = pd.concat(calibration_frames, ignore_index=True) if calibration_frames else pd.DataFrame()
    summary.to_csv(args.summary_output, index=False)
    if rankic_frames:
        pd.concat(rankic_frames, ignore_index=True).to_csv(args.rankic_output, index=False)
    if board_rankic_frames:
        pd.concat(board_rankic_frames, ignore_index=True).to_csv(args.board_rankic_output, index=False)
    if portfolio_frames:
        pd.concat(portfolio_frames, ignore_index=True).to_csv(args.portfolio_output, index=False)
    if risk_frames:
        pd.concat(risk_frames, ignore_index=True).to_csv(args.risk_audit_output, index=False)
    calibration.to_csv(args.calibration_output, index=False)
    write_report(summary, calibration, args)


def main() -> None:
    args = parse_args()
    data_path = Path(args.data)
    manifest_path = Path(args.manifest)
    for output in [
        args.summary_output,
        args.rankic_output,
        args.board_rankic_output,
        args.portfolio_output,
        args.risk_audit_output,
        args.calibration_output,
        args.report_output,
    ]:
        Path(output).parent.mkdir(parents=True, exist_ok=True)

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

    print(f"P45 sample {sample_label}: loading {len(selected_symbols)} symbols", flush=True)
    ohlcv = load_selected_ohlcv(data_path, set(selected_symbols), args.start_date)
    print(f"P45 sample {sample_label}: building features from {len(ohlcv)} OHLCV rows", flush=True)
    features = build_financial_features(
        ohlcv,
        horizons=args.horizons,
        market_symbols=selected_symbols,
        train_end=args.train_end,
        val_end=args.val_end,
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

    summary_rows: list[dict] = []
    rankic_frames: list[pd.DataFrame] = []
    board_rankic_frames: list[pd.DataFrame] = []
    portfolio_frames: list[pd.DataFrame] = []
    risk_frames: list[pd.DataFrame] = []
    calibration_frames: list[pd.DataFrame] = []

    for horizon in args.horizons:
        print(f"P45 h{horizon}: training risk-aware rankers", flush=True)
        target_col = f"target_return_{horizon}"
        data = features.dropna(subset=feature_cols_risk + [target_col]).copy()
        data = add_training_target(data, target_col, "cross_sectional_zscore")
        train_full = data[data["split"] == "train"].copy()
        val = data[data["split"] == "val"].copy()
        test = data[data["split"] == "test"].copy()
        train = cap_rows(train_full, args.max_train_rows, args.seed + horizon)
        if train.empty or val.empty or test.empty:
            print(f"P45 h{horizon}: empty split, skipped", flush=True)
            continue

        baseline = fit_hgb(train, feature_cols, args, seed_offset=horizon)
        risk_feature = fit_hgb(train, feature_cols_risk, args, seed_offset=horizon * 3)
        risk_weighted = fit_hgb(
            train,
            feature_cols_risk,
            args,
            seed_offset=horizon * 7,
            sample_weight=train["sample_weight_risk_aware"],
        )

        val_eval = val[["date", "symbol", "board_group", "target", "risk_score", "low_liquidity_flag", "very_low_liquidity_flag", "low_price_flag", "st_like_flag"]].copy()
        test_eval = test[["date", "symbol", "board_group", "target", "risk_score", "low_liquidity_flag", "very_low_liquidity_flag", "low_price_flag", "st_like_flag"]].copy()
        val_eval["global_hgb_score"] = baseline.predict(val[feature_cols])
        val_eval["risk_feature_hgb_score"] = risk_feature.predict(val[feature_cols_risk])
        val_eval["risk_weighted_hgb_score"] = risk_weighted.predict(val[feature_cols_risk])
        test_eval["global_hgb_score"] = baseline.predict(test[feature_cols])
        test_eval["risk_feature_hgb_score"] = risk_feature.predict(test[feature_cols_risk])
        test_eval["risk_weighted_hgb_score"] = risk_weighted.predict(test[feature_cols_risk])

        shrinkage, calibration = select_shrinkage(val_eval, "risk_weighted_hgb_score", args)
        guard_shrinkage, guard_calibration = select_guarded_shrinkage(
            val_eval,
            "risk_weighted_hgb_score",
            "global_hgb_score",
            args,
        )
        calibration = pd.concat([calibration, guard_calibration], ignore_index=True, sort=False)
        calibration.insert(0, "sample_label", sample_label)
        calibration.insert(1, "horizon", horizon)
        calibration_frames.append(calibration)
        test_eval["risk_weighted_calibrated_score"] = test_eval["risk_weighted_hgb_score"] * (
            1.0 - shrinkage * test_eval["risk_score"]
        )
        test_eval["risk_guarded_calibrated_score"] = test_eval["risk_weighted_hgb_score"] * (
            1.0 - guard_shrinkage * test_eval["risk_score"]
        )
        print(f"P45 h{horizon}: selected cost_shrinkage={shrinkage:.2f} guard_shrinkage={guard_shrinkage:.2f}", flush=True)

        for score_col, model_name in [
            ("global_hgb_score", "global_hgb"),
            ("risk_feature_hgb_score", "risk_feature_hgb"),
            ("risk_weighted_hgb_score", "risk_weighted_hgb"),
            ("risk_weighted_calibrated_score", "risk_weighted_calibrated"),
            ("risk_guarded_calibrated_score", "risk_guarded_calibrated"),
        ]:
            summary, rankic, board_rankic, portfolio, top_risk = summarize_score(
                test_eval,
                score_col,
                model_name,
                sample_label,
                horizon,
                args,
            )
            summary["selected_shrinkage"] = shrinkage if model_name == "risk_weighted_calibrated" else np.nan
            if model_name == "risk_guarded_calibrated":
                summary["selected_shrinkage"] = guard_shrinkage
            summary_rows.append(summary)
            rankic_frames.append(rankic)
            board_rankic_frames.append(board_rankic)
            portfolio_frames.append(portfolio)
            risk_frames.append(top_risk)

        save_outputs(args, summary_rows, rankic_frames, board_rankic_frames, portfolio_frames, risk_frames, calibration_frames)
        print(f"P45 h{horizon}: saved partial outputs", flush=True)

    save_outputs(args, summary_rows, rankic_frames, board_rankic_frames, portfolio_frames, risk_frames, calibration_frames)
    summary = pd.DataFrame(summary_rows)
    print(f"Saved summary: {args.summary_output}", flush=True)
    print(summary.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
