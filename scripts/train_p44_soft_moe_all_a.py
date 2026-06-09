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
    parser = argparse.ArgumentParser(description="P44 constrained soft MoE for all-A HGB experts.")
    parser.add_argument(
        "--data",
        default=str(PROJECT_ROOT / "data" / "processed" / "baostock_all_a_daily_ohlcv.csv"),
    )
    parser.add_argument(
        "--manifest",
        default=str(PROJECT_ROOT / "configs" / "baostock_all_a_universe.csv"),
    )
    parser.add_argument("--sample-size", default="3000")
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
    parser.add_argument("--max-global-train-rows", type=int, default=320_000)
    parser.add_argument("--max-board-train-rows", type=int, default=120_000)
    parser.add_argument("--max-regime-train-rows", type=int, default=160_000)
    parser.add_argument("--min-board-train-rows", type=int, default=30_000)
    parser.add_argument("--min-regime-train-rows", type=int, default=80_000)
    parser.add_argument("--regime-min-volume-z", type=float, default=-0.5)
    parser.add_argument("--regime-max-atr-abs", type=float, default=1.25)
    parser.add_argument("--gate-grid", choices=["light", "full"], default="light")
    parser.add_argument("--hgb-max-iter", type=int, default=70)
    parser.add_argument("--hgb-learning-rate", type=float, default=0.03)
    parser.add_argument("--hgb-max-leaf-nodes", type=int, default=31)
    parser.add_argument("--hgb-l2", type=float, default=0.02)
    parser.add_argument(
        "--summary-output",
        default=str(PROJECT_ROOT / "results" / "metrics" / "p44_soft_moe_summary.csv"),
    )
    parser.add_argument(
        "--rankic-output",
        default=str(PROJECT_ROOT / "results" / "metrics" / "p44_soft_moe_rankic_by_date.csv"),
    )
    parser.add_argument(
        "--board-rankic-output",
        default=str(PROJECT_ROOT / "results" / "metrics" / "p44_soft_moe_rankic_by_board_date.csv"),
    )
    parser.add_argument(
        "--portfolio-output",
        default=str(PROJECT_ROOT / "results" / "metrics" / "p44_soft_moe_portfolio_by_date.csv"),
    )
    parser.add_argument(
        "--gate-audit-output",
        default=str(PROJECT_ROOT / "results" / "metrics" / "p44_soft_moe_gate_audit.csv"),
    )
    parser.add_argument(
        "--config-output",
        default=str(PROJECT_ROOT / "results" / "metrics" / "p44_soft_moe_selected_configs.csv"),
    )
    parser.add_argument(
        "--report-output",
        default=str(PROJECT_ROOT / "results" / "metrics" / "p44_soft_moe_report.md"),
    )
    return parser.parse_args()


def fit_hgb(frame: pd.DataFrame, feature_cols: list[str], args: argparse.Namespace, seed_offset: int = 0) -> HistGradientBoostingRegressor:
    model = HistGradientBoostingRegressor(
        max_iter=args.hgb_max_iter,
        learning_rate=args.hgb_learning_rate,
        max_leaf_nodes=args.hgb_max_leaf_nodes,
        l2_regularization=args.hgb_l2,
        early_stopping=False,
        random_state=args.seed + seed_offset,
    )
    model.fit(frame[feature_cols], frame["train_target"])
    return model


def sigmoid(values: pd.Series | np.ndarray) -> pd.Series:
    series = pd.Series(values).astype(float).clip(-6.0, 6.0)
    return 1.0 / (1.0 + np.exp(-series))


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


def add_gate_features(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    volume_z = out.get("volume_z_20", pd.Series(0.0, index=out.index)).fillna(0.0)
    atr_z = out.get("kline_atr_z_60", pd.Series(0.0, index=out.index)).fillna(0.0)
    trend = out.get("kline_trend_strength_20", pd.Series(0.0, index=out.index)).fillna(0.0)
    shock_cols = [
        column
        for column in ["kline_range_shock_regime", "kline_volume_shock_regime", "kline_gap_shock_regime"]
        if column in out.columns
    ]
    shock = out[shock_cols].abs().max(axis=1).fillna(0.0) if shock_cols else pd.Series(0.0, index=out.index)
    out["gate_liquidity_conf"] = sigmoid(volume_z).to_numpy()
    out["gate_vol_stability"] = (1.0 - (atr_z.abs() / 3.0).clip(0.0, 1.0)).to_numpy()
    out["gate_trend_conf"] = (trend.abs() / 2.0).clip(0.0, 1.0).to_numpy()
    out["gate_shock_risk"] = (shock / 2.0).clip(0.0, 1.0).to_numpy()
    return out


def apply_soft_gate(frame: pd.DataFrame, params: dict[str, float], score_col: str = "soft_moe_score") -> pd.DataFrame:
    out = add_gate_features(frame)
    board_available = out.get("board_expert_available", pd.Series(0.0, index=out.index)).astype(float)
    regime_available = out.get("regime_expert_available", pd.Series(0.0, index=out.index)).astype(float)
    board_conf = board_available * (0.25 + 0.75 * out["gate_trend_conf"]) * (1.0 - 0.25 * out["gate_shock_risk"])
    regime_conf = (
        regime_available
        * out["gate_liquidity_conf"]
        * out["gate_vol_stability"]
        * (1.0 - 0.50 * out["gate_shock_risk"])
    )
    global_raw = params["global_base"] + params["shock_global_boost"] * out["gate_shock_risk"]
    board_raw = params["board_gain"] * board_conf
    regime_raw = params["regime_gain"] * regime_conf
    denom = (global_raw + board_raw + regime_raw).replace(0, np.nan)
    out["weight_global"] = (global_raw / denom).fillna(1.0)
    out["weight_board"] = (board_raw / denom).fillna(0.0)
    out["weight_regime"] = (regime_raw / denom).fillna(0.0)
    out[score_col] = (
        out["weight_global"] * out["global_hgb_score"]
        + out["weight_board"] * out["board_moe_hgb_score"]
        + out["weight_regime"] * out["regime_hgb_score"]
    )
    return out


def candidate_params(grid: str) -> list[dict[str, float]]:
    if grid == "light":
        global_bases = [0.60, 0.80]
        board_gains = [0.05, 0.20]
        regime_gains = [0.05, 0.20]
        shock_boosts = [0.00, 0.20]
    else:
        global_bases = [0.60, 0.75, 0.90]
        board_gains = [0.05, 0.15, 0.30]
        regime_gains = [0.05, 0.15, 0.30]
        shock_boosts = [0.00, 0.15, 0.30]
    params: list[dict[str, float]] = []
    for global_base in global_bases:
        for board_gain in board_gains:
            for regime_gain in regime_gains:
                for shock_global_boost in shock_boosts:
                    params.append(
                        {
                            "global_base": global_base,
                            "board_gain": board_gain,
                            "regime_gain": regime_gain,
                            "shock_global_boost": shock_global_boost,
                        }
                    )
    return params


def validation_metrics(frame: pd.DataFrame, score_col: str, args: argparse.Namespace) -> dict[str, float]:
    rankic = rankic_by_date(frame, score_col, min_assets=args.min_assets_per_date)
    portfolio = portfolio_by_date(
        frame,
        score_col,
        top_k=args.top_k,
        cost_bps=args.cost_bps,
        min_assets=args.min_assets_per_date,
    )
    return {
        "rankic_mean": float(rankic["rankic"].mean()) if not rankic.empty else np.nan,
        "positive_rate": float((rankic["rankic"] > 0).mean()) if not rankic.empty else np.nan,
        "mean_net_long_only_return": float(portfolio["net_long_only_return"].mean()) if not portfolio.empty else np.nan,
        "mean_top_minus_bottom_return": float(portfolio["top_minus_bottom_return"].mean()) if not portfolio.empty else np.nan,
        "mean_turnover": float(portfolio["turnover"].mean()) if not portfolio.empty else np.nan,
    }


def select_gate_config(val_eval: pd.DataFrame, args: argparse.Namespace) -> tuple[dict[str, float], pd.DataFrame]:
    rows: list[dict] = []
    for idx, params in enumerate(candidate_params(args.gate_grid)):
        candidate = apply_soft_gate(val_eval, params)
        metrics = validation_metrics(candidate, "soft_moe_score", args)
        rows.append({"candidate_id": idx, **params, **metrics})
    table = pd.DataFrame(rows)
    table["rankic_score"] = normalize(table["rankic_mean"], True)
    table["net_score"] = normalize(table["mean_net_long_only_return"], True)
    table["spread_score"] = normalize(table["mean_top_minus_bottom_return"], True)
    table["turnover_score"] = normalize(table["mean_turnover"], False)
    table["selection_score"] = (
        0.45 * table["rankic_score"]
        + 0.30 * table["net_score"]
        + 0.15 * table["spread_score"]
        + 0.10 * table["turnover_score"]
    )
    best = table.sort_values("selection_score", ascending=False).iloc[0].to_dict()
    params = {
        "global_base": float(best["global_base"]),
        "board_gain": float(best["board_gain"]),
        "regime_gain": float(best["regime_gain"]),
        "shock_global_boost": float(best["shock_global_boost"]),
    }
    return params, table


def summarize_score(
    frame: pd.DataFrame,
    score_col: str,
    model_name: str,
    sample_label: str,
    horizon: int,
    args: argparse.Namespace,
) -> tuple[dict, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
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
        "board_neutral_positive_rate": float((neutral_rankic["rankic"] > 0).mean())
        if not neutral_rankic.empty
        else np.nan,
        "within_board_rankic_mean": float(board_rankic["rankic"].mean()) if not board_rankic.empty else np.nan,
        "within_board_positive_rate": float((board_rankic["rankic"] > 0).mean()) if not board_rankic.empty else np.nan,
        "mean_top_minus_bottom_return": float(portfolio["top_minus_bottom_return"].mean())
        if not portfolio.empty
        else np.nan,
        "mean_net_long_only_return": float(portfolio["net_long_only_return"].mean()) if not portfolio.empty else np.nan,
        "mean_turnover": float(portfolio["turnover"].mean()) if not portfolio.empty else np.nan,
    }
    return summary, rankic, board_rankic, portfolio


def gate_audit(frame: pd.DataFrame, sample_label: str, horizon: int, params: dict[str, float]) -> pd.DataFrame:
    gated = add_gate_features(frame)
    rows: list[pd.DataFrame] = []
    for key in ["board_group"]:
        audit = (
            gated.groupby(key, as_index=False)
            .agg(
                rows=("symbol", "count"),
                symbols=("symbol", "nunique"),
                mean_weight_global=("weight_global", "mean"),
                mean_weight_board=("weight_board", "mean"),
                mean_weight_regime=("weight_regime", "mean"),
                mean_liquidity_conf=("gate_liquidity_conf", "mean"),
                mean_vol_stability=("gate_vol_stability", "mean"),
                mean_shock_risk=("gate_shock_risk", "mean"),
            )
            .rename(columns={key: "bucket"})
        )
        audit.insert(0, "bucket_type", key)
        rows.append(audit)
    regime = gated.copy()
    regime["vol_bucket"] = pd.cut(
        regime["gate_vol_stability"],
        bins=[-np.inf, 0.33, 0.66, np.inf],
        labels=["unstable_vol", "mid_vol", "stable_vol"],
    ).astype(str)
    vol_audit = (
        regime.groupby("vol_bucket", as_index=False)
        .agg(
            rows=("symbol", "count"),
            symbols=("symbol", "nunique"),
            mean_weight_global=("weight_global", "mean"),
            mean_weight_board=("weight_board", "mean"),
            mean_weight_regime=("weight_regime", "mean"),
            mean_liquidity_conf=("gate_liquidity_conf", "mean"),
            mean_vol_stability=("gate_vol_stability", "mean"),
            mean_shock_risk=("gate_shock_risk", "mean"),
        )
        .rename(columns={"vol_bucket": "bucket"})
    )
    vol_audit.insert(0, "bucket_type", "vol_stability")
    rows.append(vol_audit)
    out = pd.concat(rows, ignore_index=True)
    out.insert(0, "sample_label", sample_label)
    out.insert(1, "horizon", horizon)
    for key, value in params.items():
        out[key] = value
    return out


def write_report(summary: pd.DataFrame, configs: pd.DataFrame, gate: pd.DataFrame, args: argparse.Namespace) -> None:
    path = Path(args.report_output)
    path.parent.mkdir(parents=True, exist_ok=True)
    best = summary.sort_values(["horizon", "board_neutral_rankic_mean"], ascending=[True, False]).groupby("horizon").head(1)
    lines = [
        "# P44 Constrained Soft MoE",
        "",
        "目的：把 P33 的 hard board MoE 升级为可解释的 soft regime gate，重点处理 P43 暴露出的高换手和板块 beta 风险。",
        "",
        "专家：global_hgb / board_moe_hgb / liquidity_regime_hgb。",
        "",
        "gate 特征：board expert availability、volume_z_20、kline_atr_z_60、kline_trend_strength_20、range/volume/gap shock regime。",
        "",
        "## Selected Gate Configs",
        "",
        configs.to_markdown(index=False, floatfmt=".6f") if not configs.empty else "No configs.",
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
            ]
        ].to_markdown(index=False, floatfmt=".6f")
        if not best.empty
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
                "within_board_rankic_mean",
                "mean_top_minus_bottom_return",
                "mean_net_long_only_return",
                "mean_turnover",
            ]
        ].sort_values(["horizon", "model"]).to_markdown(index=False, floatfmt=".6f")
        if not summary.empty
        else "No summary.",
        "",
        "## Gate Audit Preview",
        "",
        gate.head(30).to_markdown(index=False, floatfmt=".6f") if not gate.empty else "No gate audit.",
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
    symbols = eligible["symbol"].sort_values().to_numpy()
    rng = np.random.default_rng(args.seed)
    rng.shuffle(symbols)
    sample_size = parse_sample_size(args.sample_size, len(symbols))
    selected_symbols = list(symbols[:sample_size])
    sample_label = "all" if sample_size == len(symbols) else str(sample_size)

    print(f"P44 sample {sample_label}: loading {len(selected_symbols)} symbols", flush=True)
    ohlcv = load_selected_ohlcv(data_path, set(selected_symbols), args.start_date)
    print(f"P44 sample {sample_label}: building features from {len(ohlcv)} OHLCV rows", flush=True)
    features = build_financial_features(
        ohlcv,
        horizons=args.horizons,
        market_symbols=selected_symbols,
        train_end=args.train_end,
        val_end=args.val_end,
    )
    features["board_group"] = features["symbol"].map(infer_board_group)
    feature_cols = [column for column in finlite_feature_columns() if column in features.columns]
    gate_feature_cols = [
        column
        for column in [
            "volume_z_20",
            "kline_atr_z_60",
            "kline_trend_strength_20",
            "kline_range_shock_regime",
            "kline_volume_shock_regime",
            "kline_gap_shock_regime",
        ]
        if column in features.columns
    ]
    features = features.dropna(subset=feature_cols).copy()

    summary_rows: list[dict] = []
    rankic_frames: list[pd.DataFrame] = []
    board_rankic_frames: list[pd.DataFrame] = []
    portfolio_frames: list[pd.DataFrame] = []
    gate_frames: list[pd.DataFrame] = []
    config_rows: list[dict] = []
    output_paths = [
        args.summary_output,
        args.rankic_output,
        args.board_rankic_output,
        args.portfolio_output,
        args.gate_audit_output,
        args.config_output,
        args.report_output,
    ]
    for output in output_paths:
        Path(output).parent.mkdir(parents=True, exist_ok=True)

    for horizon in args.horizons:
        print(f"P44 h{horizon}: training experts", flush=True)
        target_col = f"target_return_{horizon}"
        data = features.dropna(subset=feature_cols + [target_col]).copy()
        data = add_training_target(data, target_col, "cross_sectional_zscore")
        train_full = data[data["split"] == "train"].copy()
        val = data[data["split"] == "val"].copy()
        test = data[data["split"] == "test"].copy()
        train_global = cap_rows(train_full, args.max_global_train_rows, args.seed + horizon)
        if train_global.empty or val.empty or test.empty:
            print(f"P44 h{horizon}: empty split, skipped", flush=True)
            continue

        global_hgb = fit_hgb(train_global, feature_cols, args, seed_offset=horizon)
        regime_mask = (
            train_full["volume_z_20"].fillna(0.0).ge(args.regime_min_volume_z)
            & train_full["kline_atr_z_60"].fillna(0.0).abs().le(args.regime_max_atr_abs)
        )
        regime_train_full = train_full[regime_mask].copy()
        if len(regime_train_full) >= args.min_regime_train_rows:
            regime_train = cap_rows(regime_train_full, args.max_regime_train_rows, args.seed + horizon * 11)
            regime_hgb = fit_hgb(regime_train, feature_cols, args, seed_offset=horizon * 11)
            regime_available = 1.0
            print(f"P44 h{horizon}: regime expert train_rows={len(regime_train)}", flush=True)
        else:
            regime_hgb = global_hgb
            regime_available = 0.0
            print(f"P44 h{horizon}: regime expert skipped train_rows={len(regime_train_full)}", flush=True)

        eval_cols = ["date", "symbol", "board_group", "target"] + gate_feature_cols
        val_eval = val[eval_cols].copy()
        test_eval = test[eval_cols].copy()
        for frame, source in [(val_eval, val), (test_eval, test)]:
            frame["global_hgb_score"] = global_hgb.predict(source[feature_cols])
            frame["board_moe_hgb_score"] = frame["global_hgb_score"].copy()
            frame["regime_hgb_score"] = regime_hgb.predict(source[feature_cols])
            frame["board_expert_available"] = 0.0
            frame["regime_expert_available"] = regime_available

        for board, board_train_full in train_full.groupby("board_group", sort=True):
            if len(board_train_full) < args.min_board_train_rows:
                print(f"P44 h{horizon}: board {board} skipped train_rows={len(board_train_full)}", flush=True)
                continue
            board_train = cap_rows(board_train_full, args.max_board_train_rows, args.seed + horizon + len(board))
            expert = fit_hgb(board_train, feature_cols, args, seed_offset=horizon + len(board) * 17)
            for frame, source in [(val_eval, val), (test_eval, test)]:
                mask = source["board_group"] == board
                if mask.any():
                    frame.loc[mask.to_numpy(), "board_moe_hgb_score"] = expert.predict(source.loc[mask, feature_cols])
                    frame.loc[mask.to_numpy(), "board_expert_available"] = 1.0
            print(f"P44 h{horizon}: board {board} expert train_rows={len(board_train)}", flush=True)

        params, candidate_table = select_gate_config(val_eval, args)
        soft_test = apply_soft_gate(test_eval, params)
        soft_val_metrics = candidate_table.sort_values("selection_score", ascending=False).iloc[0].to_dict()
        config_rows.append(
            {
                "sample_label": sample_label,
                "horizon": horizon,
                **params,
                "val_selection_score": soft_val_metrics["selection_score"],
                "val_rankic_mean": soft_val_metrics["rankic_mean"],
                "val_net_long_only": soft_val_metrics["mean_net_long_only_return"],
                "val_turnover": soft_val_metrics["mean_turnover"],
            }
        )
        print(f"P44 h{horizon}: selected gate {params}", flush=True)

        test_eval = soft_test
        for score_col, model_name in [
            ("global_hgb_score", "global_hgb"),
            ("board_moe_hgb_score", "board_moe_hgb"),
            ("regime_hgb_score", "liquidity_regime_hgb"),
            ("soft_moe_score", "soft_moe_hgb"),
        ]:
            summary, rankic, board_rankic, portfolio = summarize_score(
                test_eval,
                score_col,
                model_name,
                sample_label,
                horizon,
                args,
            )
            summary_rows.append(summary)
            rankic_frames.append(rankic)
            board_rankic_frames.append(board_rankic)
            portfolio_frames.append(portfolio)

        gate_frames.append(gate_audit(test_eval, sample_label, horizon, params))
        summary_df = pd.DataFrame(summary_rows)
        config_df = pd.DataFrame(config_rows)
        gate_df = pd.concat(gate_frames, ignore_index=True)
        summary_df.to_csv(args.summary_output, index=False)
        pd.concat(rankic_frames, ignore_index=True).to_csv(args.rankic_output, index=False)
        pd.concat(board_rankic_frames, ignore_index=True).to_csv(args.board_rankic_output, index=False)
        pd.concat(portfolio_frames, ignore_index=True).to_csv(args.portfolio_output, index=False)
        gate_df.to_csv(args.gate_audit_output, index=False)
        config_df.to_csv(args.config_output, index=False)
        write_report(summary_df, config_df, gate_df, args)
        print(f"P44 h{horizon}: saved partial outputs", flush=True)

    summary_df = pd.DataFrame(summary_rows)
    config_df = pd.DataFrame(config_rows)
    gate_df = pd.concat(gate_frames, ignore_index=True) if gate_frames else pd.DataFrame()
    summary_df.to_csv(args.summary_output, index=False)
    if rankic_frames:
        pd.concat(rankic_frames, ignore_index=True).to_csv(args.rankic_output, index=False)
    if board_rankic_frames:
        pd.concat(board_rankic_frames, ignore_index=True).to_csv(args.board_rankic_output, index=False)
    if portfolio_frames:
        pd.concat(portfolio_frames, ignore_index=True).to_csv(args.portfolio_output, index=False)
    gate_df.to_csv(args.gate_audit_output, index=False)
    config_df.to_csv(args.config_output, index=False)
    write_report(summary_df, config_df, gate_df, args)
    print(f"Saved summary: {args.summary_output}", flush=True)
    print(summary_df.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
