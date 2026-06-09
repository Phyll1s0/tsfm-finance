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

from tsfm_finance.data.features import (  # noqa: E402
    _infer_market_region,
    _infer_theme_group,
    build_financial_features,
    finlite_feature_columns,
)

from evaluate_p30_all_a_scale_effect import (  # noqa: E402
    cap_rows,
    load_selected_ohlcv,
    manifest_metadata,
    parse_sample_size,
    summarize_availability,
)
from evaluate_p46_all_a_rolling_validation import (  # noqa: E402
    add_regime_columns,
    max_drawdown,
    regime_breakdown,
    rolling_windows,
)
from train_p33_board_neutral_moe import infer_board_group  # noqa: E402
from train_p45_risk_aware_ranker import (  # noqa: E402
    fit_hgb,
    normalize,
    select_guarded_shrinkage,
    st_like,
    summarize_score,
    top_risk_by_date,
    validation_metrics,
)


MARKET_COLUMNS = [
    "market_return",
    "market_return_mean_20",
    "market_realized_vol_20",
    "regional_market_return",
    "regional_market_return_mean_20",
    "regional_market_realized_vol_20",
    "theme_market_return",
    "theme_market_return_mean_20",
    "theme_market_realized_vol_20",
]

RISK_COLUMNS = [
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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="P48 low-memory all-A rolling validation for risk-aware rankers."
    )
    parser.add_argument(
        "--data",
        default=str(PROJECT_ROOT / "data" / "processed" / "baostock_all_a_daily_ohlcv.csv"),
    )
    parser.add_argument(
        "--manifest",
        default=str(PROJECT_ROOT / "configs" / "baostock_all_a_universe.csv"),
    )
    parser.add_argument("--sample-size", default="3000")
    parser.add_argument("--horizons", type=int, nargs="+", default=[20, 30])
    parser.add_argument("--start-date", default="2016-01-01")
    parser.add_argument("--min-history-days", type=int, default=720)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=250)
    parser.add_argument("--min-assets-per-date", type=int, default=20)
    parser.add_argument("--min-assets-per-board-date", type=int, default=8)
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--cost-bps", type=float, default=10.0)
    parser.add_argument("--max-train-rows", type=int, default=240_000)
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
    parser.add_argument(
        "--liquidity-guard-penalties",
        type=float,
        nargs="+",
        default=[0.0, 0.005, 0.01, 0.02, 0.05, 0.10],
    )
    parser.add_argument("--liquidity-guard-rate-tolerance", type=float, default=0.02)
    parser.add_argument("--liquidity-guard-min-improvement", type=float, default=0.01)
    parser.add_argument("--embargo-calendar-multiplier", type=float, default=2.0)
    parser.add_argument("--max-windows", type=int, default=0, help="0 means all windows.")
    parser.add_argument(
        "--summary-output",
        default=str(PROJECT_ROOT / "results" / "metrics" / "p48_lowmem_rolling_summary.csv"),
    )
    parser.add_argument(
        "--window-output",
        default=str(PROJECT_ROOT / "results" / "metrics" / "p48_lowmem_rolling_by_window.csv"),
    )
    parser.add_argument(
        "--rankic-output",
        default=str(PROJECT_ROOT / "results" / "metrics" / "p48_lowmem_rolling_rankic_by_date.csv"),
    )
    parser.add_argument(
        "--portfolio-output",
        default=str(PROJECT_ROOT / "results" / "metrics" / "p48_lowmem_rolling_portfolio_by_date.csv"),
    )
    parser.add_argument(
        "--risk-output",
        default=str(PROJECT_ROOT / "results" / "metrics" / "p48_lowmem_rolling_top_risk_by_date.csv"),
    )
    parser.add_argument(
        "--regime-output",
        default=str(PROJECT_ROOT / "results" / "metrics" / "p48_lowmem_regime_breakdown.csv"),
    )
    parser.add_argument(
        "--report-output",
        default=str(PROJECT_ROOT / "results" / "metrics" / "p48_lowmem_rolling_report.md"),
    )
    return parser.parse_args()


def date_bounds(spec: dict[str, str], horizon: int, args: argparse.Namespace) -> tuple[pd.Timestamp, pd.Timestamp, pd.Timestamp, pd.Timestamp, int]:
    train_end = pd.Timestamp(spec["train_end"])
    val_end = pd.Timestamp(spec["val_end"])
    test_end = pd.Timestamp(spec["test_end"])
    embargo_days = int(np.ceil(horizon * args.embargo_calendar_multiplier))
    embargo = pd.Timedelta(days=embargo_days)
    return train_end, val_end, test_end, embargo, embargo_days


def load_selected_ohlcv_until(
    path: Path,
    selected_symbols: set[str],
    start_date: str,
    end_date: str,
    usecols: list[str] | None = None,
) -> pd.DataFrame:
    chunks: list[pd.DataFrame] = []
    for chunk in pd.read_csv(path, usecols=usecols, chunksize=500_000):
        chunk["symbol"] = chunk["symbol"].astype(str)
        chunk = chunk[chunk["symbol"].isin(selected_symbols)].copy()
        if chunk.empty:
            continue
        chunk["date"] = pd.to_datetime(chunk["date"], errors="coerce")
        mask = (chunk["date"] >= pd.Timestamp(start_date)) & (chunk["date"] <= pd.Timestamp(end_date))
        chunk = chunk[mask]
        if not chunk.empty:
            chunks.append(chunk)
    if not chunks:
        columns = usecols or ["symbol", "date", "open", "high", "low", "close", "volume"]
        return pd.DataFrame(columns=columns)
    return pd.concat(chunks, ignore_index=True)


def select_symbols(data_path: Path, manifest_path: Path, args: argparse.Namespace) -> tuple[list[str], str, pd.DataFrame]:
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
    return selected_symbols, sample_label, metadata


def rolling_mean_vol(
    frame: pd.DataFrame,
    group_cols: list[str],
    value_col: str,
    mean_col: str,
    vol_col: str,
) -> pd.DataFrame:
    out = frame.sort_values(group_cols + ["date"]).copy()
    grouped = out.groupby(group_cols, sort=False)[value_col]
    out[mean_col] = grouped.transform(lambda values: values.rolling(20, min_periods=20).mean())
    out[vol_col] = grouped.transform(
        lambda values: np.sqrt(values.pow(2).rolling(20, min_periods=20).sum())
    )
    return out


def build_global_context(
    data_path: Path,
    selected_symbols: list[str],
    horizon: int,
    spec: dict[str, str],
    args: argparse.Namespace,
) -> dict[str, pd.DataFrame]:
    selected = set(selected_symbols)
    close_volume = load_selected_ohlcv_until(
        data_path,
        selected,
        args.start_date,
        spec["test_end"],
        usecols=["symbol", "date", "close", "volume"],
    )
    if close_volume.empty:
        raise ValueError("no OHLCV rows were loaded for the selected universe")
    close_volume = close_volume.sort_values(["symbol", "date"]).reset_index(drop=True)
    close_volume["close"] = pd.to_numeric(close_volume["close"], errors="coerce")
    close_volume["volume"] = pd.to_numeric(close_volume["volume"], errors="coerce")
    close_volume["market_region"] = close_volume["symbol"].map(_infer_market_region)
    close_volume["theme_group"] = close_volume["symbol"].map(_infer_theme_group)
    close_volume["log_close"] = np.log(close_volume["close"])
    close_volume["log_return"] = close_volume.groupby("symbol")["log_close"].diff()
    close_volume["target_return"] = close_volume.groupby("symbol")["log_close"].shift(-horizon) - close_volume["log_close"]
    close_volume["amount_proxy_context"] = close_volume["close"] * close_volume["volume"]
    close_volume["amount_pct_by_date_context"] = close_volume.groupby("date")["amount_proxy_context"].rank(
        pct=True,
        method="average",
    )

    target_stats = (
        close_volume.groupby("date", as_index=False)["target_return"]
        .agg(target_mean="mean", target_std=lambda values: values.std(ddof=0))
        .sort_values("date")
    )
    target_stats["target_std"] = target_stats["target_std"].replace(0, np.nan)
    liquidity = close_volume[["symbol", "date", "amount_pct_by_date_context"]].copy()

    market = (
        close_volume.groupby("date", as_index=False)["log_return"]
        .mean()
        .rename(columns={"log_return": "market_return"})
        .sort_values("date")
    )
    market["market_return_mean_20"] = market["market_return"].rolling(20, min_periods=20).mean()
    market["market_realized_vol_20"] = np.sqrt(market["market_return"].pow(2).rolling(20, min_periods=20).sum())

    regional = (
        close_volume.groupby(["market_region", "date"], as_index=False)["log_return"]
        .mean()
        .rename(columns={"log_return": "regional_market_return"})
    )
    regional = rolling_mean_vol(
        regional,
        ["market_region"],
        "regional_market_return",
        "regional_market_return_mean_20",
        "regional_market_realized_vol_20",
    )

    theme = (
        close_volume.groupby(["theme_group", "date"], as_index=False)["log_return"]
        .mean()
        .rename(columns={"log_return": "theme_market_return"})
    )
    theme = rolling_mean_vol(
        theme,
        ["theme_group"],
        "theme_market_return",
        "theme_market_return_mean_20",
        "theme_market_realized_vol_20",
    )
    return {
        "market": market,
        "regional": regional,
        "theme": theme,
        "target_stats": target_stats,
        "liquidity": liquidity,
    }


def override_market_context(features: pd.DataFrame, context: dict[str, pd.DataFrame]) -> pd.DataFrame:
    out = features.drop(columns=[column for column in MARKET_COLUMNS if column in features.columns], errors="ignore")
    out = out.drop(
        columns=[
            "excess_return",
            "regional_excess_return",
            "theme_excess_return",
        ],
        errors="ignore",
    )
    out = out.merge(context["market"], on="date", how="left")
    out = out.merge(context["regional"], on=["market_region", "date"], how="left")
    out = out.merge(context["theme"], on=["theme_group", "date"], how="left")
    out["excess_return"] = out["log_return"] - out["market_return"]
    out["regional_excess_return"] = out["log_return"] - out["regional_market_return"]
    out["theme_excess_return"] = out["log_return"] - out["theme_market_return"]
    return out


def add_lowmem_risk_features(features: pd.DataFrame, context: dict[str, pd.DataFrame], args: argparse.Namespace) -> pd.DataFrame:
    out = features.merge(context["liquidity"], on=["symbol", "date"], how="left")
    out["amount_proxy"] = pd.to_numeric(out["close"], errors="coerce") * pd.to_numeric(out["volume"], errors="coerce")
    out["log_amount_proxy"] = np.log1p(out["amount_proxy"].clip(lower=0))
    out["amount_pct_by_date"] = out["amount_pct_by_date_context"].fillna(0.5)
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
    return out.drop(columns=["amount_pct_by_date_context"], errors="ignore")


def assign_target(features: pd.DataFrame, horizon: int, context: dict[str, pd.DataFrame]) -> pd.DataFrame:
    target_col = f"target_return_{horizon}"
    out = features.merge(context["target_stats"], on="date", how="left")
    out["target"] = out[target_col]
    out["train_target"] = ((out[target_col] - out["target_mean"]) / out["target_std"]).replace([np.inf, -np.inf], np.nan)
    out["train_target"] = out["train_target"].fillna(0.0)
    return out.drop(columns=["target_mean", "target_std"], errors="ignore")


def downcast_float_columns(frame: pd.DataFrame, keep_float64: set[str] | None = None) -> pd.DataFrame:
    keep = keep_float64 or set()
    out = frame.copy()
    for column in out.select_dtypes(include=["float64"]).columns:
        if column not in keep:
            out[column] = out[column].astype("float32")
    return out


def make_batches(symbols: list[str], batch_size: int) -> list[list[str]]:
    return [symbols[index : index + batch_size] for index in range(0, len(symbols), batch_size)]


def build_window_horizon_frames(
    data_path: Path,
    selected_symbols: list[str],
    metadata: pd.DataFrame,
    sample_label: str,
    spec: dict[str, str],
    horizon: int,
    args: argparse.Namespace,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, list[str], list[str], dict]:
    train_end, val_end, test_end, embargo, embargo_days = date_bounds(spec, horizon, args)
    context = build_global_context(data_path, selected_symbols, horizon, spec, args)
    feature_cols_base = finlite_feature_columns()
    train_parts: list[pd.DataFrame] = []
    val_parts: list[pd.DataFrame] = []
    test_parts: list[pd.DataFrame] = []
    feature_cols: list[str] | None = None
    feature_cols_risk: list[str] | None = None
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
    for batch_index, batch_symbols in enumerate(make_batches(selected_symbols, args.batch_size), start=1):
        print(
            f"P48 {spec['window_id']} h{horizon}: feature batch {batch_index} symbols={len(batch_symbols)}",
            flush=True,
        )
        batch_ohlcv = load_selected_ohlcv_until(
            data_path,
            set(batch_symbols),
            args.start_date,
            spec["test_end"],
        )
        if batch_ohlcv.empty:
            continue
        features = build_financial_features(
            batch_ohlcv,
            horizons=[horizon],
            market_symbols=batch_symbols,
            train_end="2099-12-31",
            val_end="2099-12-31",
        )
        features = override_market_context(features, context)
        features = features.merge(metadata[["symbol", "name"]], on="symbol", how="left", suffixes=("", "_manifest"))
        if "name_manifest" in features.columns:
            features["name"] = features["name"].fillna(features["name_manifest"])
            features = features.drop(columns=["name_manifest"])
        features["board_group"] = features["symbol"].map(infer_board_group)
        features = add_lowmem_risk_features(features, context, args)
        features = assign_target(features, horizon, context)
        current_feature_cols = [column for column in feature_cols_base if column in features.columns]
        current_feature_cols_risk = current_feature_cols + [column for column in RISK_COLUMNS if column in features.columns]
        if feature_cols is None:
            feature_cols = current_feature_cols
            feature_cols_risk = current_feature_cols_risk
        required_cols = current_feature_cols_risk + ["target", "train_target", "sample_weight_risk_aware"]
        features = features.dropna(subset=required_cols).copy()
        if features.empty:
            continue
        train_mask = features["date"] <= train_end - embargo
        val_mask = (features["date"] > train_end + embargo) & (features["date"] <= val_end - embargo)
        test_mask = (features["date"] > val_end + embargo) & (features["date"] <= test_end - embargo)
        train_cols = current_feature_cols_risk + ["date", "symbol", "train_target", "sample_weight_risk_aware"]
        eval_with_features = current_feature_cols_risk + [
            column for column in eval_cols if column not in current_feature_cols_risk
        ]
        train_parts.append(downcast_float_columns(features.loc[train_mask, train_cols]))
        val_parts.append(downcast_float_columns(features.loc[val_mask, eval_with_features]))
        test_parts.append(downcast_float_columns(features.loc[test_mask, eval_with_features]))

    if feature_cols is None or feature_cols_risk is None:
        raise ValueError(f"P48 {spec['window_id']} h{horizon}: no feature columns were built")
    train = pd.concat(train_parts, ignore_index=True) if train_parts else pd.DataFrame()
    val = pd.concat(val_parts, ignore_index=True) if val_parts else pd.DataFrame()
    test = pd.concat(test_parts, ignore_index=True) if test_parts else pd.DataFrame()
    split_stats = {
        "window_id": spec["window_id"],
        "horizon": horizon,
        "train_end": spec["train_end"],
        "val_end": spec["val_end"],
        "test_end": spec["test_end"],
        "embargo_days": embargo_days,
        "train_rows": len(train),
        "val_rows": len(val),
        "test_rows": len(test),
        "train_dates": train["date"].nunique() if not train.empty else 0,
        "val_dates": val["date"].nunique() if not val.empty else 0,
        "test_dates": test["date"].nunique() if not test.empty else 0,
        "batch_size": args.batch_size,
        "sample_label": sample_label,
    }
    return train, val, test, feature_cols, feature_cols_risk, split_stats


def write_report(summary: pd.DataFrame, by_window: pd.DataFrame, regime: pd.DataFrame, args: argparse.Namespace) -> None:
    path = Path(args.report_output)
    path.parent.mkdir(parents=True, exist_ok=True)
    best = summary.sort_values(["horizon", "board_neutral_rankic_mean"], ascending=[True, False]).groupby("horizon").head(1)
    lines = [
        "# P48 Low-memory All-A Rolling Validation",
        "",
        "目的：用低内存 batch 特征构建复验 P45/P46 risk-aware 模型能否扩展到 3000 池。",
        "",
        f"- sample_size: `{args.sample_size}`",
        f"- horizons: `{args.horizons}`",
        f"- batch_size: `{args.batch_size}`",
        f"- max_train_rows: `{args.max_train_rows}`",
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
        regime.head(40).to_markdown(index=False, floatfmt=".6f") if not regime.empty else "No regime rows.",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def liquidity_validation_metrics(frame: pd.DataFrame, score_col: str, args: argparse.Namespace) -> dict[str, float]:
    metrics = validation_metrics(frame, score_col, args)
    risk = top_risk_by_date(frame, score_col, "candidate", "val", 0, args)
    metrics["top_low_liquidity_rate"] = (
        float(risk["top_low_liquidity_rate"].mean()) if not risk.empty else np.nan
    )
    metrics["top_low_price_rate"] = float(risk["top_low_price_rate"].mean()) if not risk.empty else np.nan
    metrics["top_st_like_rate"] = float(risk["top_st_like_rate"].mean()) if not risk.empty else np.nan
    return metrics


def liquidity_guarded_score(
    frame: pd.DataFrame,
    base_score_col: str,
    shrinkage: float,
    liquidity_penalty: float,
) -> pd.Series:
    liquidity_load = frame["low_liquidity_flag"].fillna(0.0) + 0.5 * frame["very_low_liquidity_flag"].fillna(0.0)
    return (
        frame[base_score_col] * (1.0 - shrinkage * frame["risk_score"].fillna(0.0))
        - liquidity_penalty * liquidity_load
    )


def select_liquidity_guard(
    val_eval: pd.DataFrame,
    base_score_col: str,
    guard_score_col: str,
    args: argparse.Namespace,
) -> tuple[float, float, pd.DataFrame]:
    guard = liquidity_validation_metrics(val_eval, guard_score_col, args)
    rows: list[dict] = []
    shrinkages = [0.0, 0.10, 0.20, 0.35, 0.50, 0.70, 0.90]
    for shrinkage in shrinkages:
        for liquidity_penalty in args.liquidity_guard_penalties:
            suffix = f"{str(shrinkage).replace('.', 'p')}_{str(liquidity_penalty).replace('.', 'p')}"
            candidate_col = f"candidate_liquidity_guard_{suffix}"
            val_eval[candidate_col] = liquidity_guarded_score(
                val_eval,
                base_score_col,
                shrinkage,
                liquidity_penalty,
            )
            metrics = liquidity_validation_metrics(val_eval, candidate_col, args)
            rows.append({"shrinkage": shrinkage, "liquidity_penalty": liquidity_penalty, **metrics})
    table = pd.DataFrame(rows)
    rankic_floor = guard["rankic_mean"] - args.guard_rankic_tolerance
    net_floor = guard["mean_net_long_only_return"] - args.guard_net_tolerance
    liquidity_ceiling = max(
        0.0,
        guard["top_low_liquidity_rate"] - args.liquidity_guard_min_improvement,
    )
    table["passes_guard"] = (
        (table["rankic_mean"] >= rankic_floor)
        & (table["mean_net_long_only_return"] >= net_floor)
        & (table["top_low_liquidity_rate"] <= liquidity_ceiling)
    )
    eligible = table[table["passes_guard"]].copy()
    if eligible.empty:
        liquidity_ceiling = guard["top_low_liquidity_rate"] + args.liquidity_guard_rate_tolerance
        table["passes_guard"] = (
            (table["rankic_mean"] >= rankic_floor)
            & (table["mean_net_long_only_return"] >= net_floor)
            & (table["top_low_liquidity_rate"] <= liquidity_ceiling)
        )
        eligible = table[table["passes_guard"]].copy()
    if eligible.empty:
        eligible = table[
            (table["rankic_mean"] >= rankic_floor) & (table["mean_net_long_only_return"] >= net_floor)
        ].copy()
    if eligible.empty:
        eligible = table.copy()
    eligible["rankic_score"] = normalize(eligible["rankic_mean"], True)
    eligible["net_score"] = normalize(eligible["mean_net_long_only_return"], True)
    eligible["liquidity_score"] = normalize(eligible["top_low_liquidity_rate"], False)
    eligible["risk_score_inv"] = normalize(eligible["top_mean_risk_score"], False)
    eligible["turnover_score"] = normalize(eligible["mean_turnover"], False)
    eligible["selection_score"] = (
        0.42 * eligible["rankic_score"]
        + 0.28 * eligible["net_score"]
        + 0.18 * eligible["liquidity_score"]
        + 0.07 * eligible["risk_score_inv"]
        + 0.05 * eligible["turnover_score"]
    )
    best = eligible.sort_values(
        ["selection_score", "top_low_liquidity_rate", "rankic_mean", "mean_net_long_only_return"],
        ascending=[False, True, False, False],
    ).iloc[0]
    table["guard_rankic_floor"] = rankic_floor
    table["guard_net_floor"] = net_floor
    table["guard_liquidity_ceiling"] = liquidity_ceiling
    table.insert(0, "selection_mode", "liquidity_guarded")
    return float(best["shrinkage"]), float(best["liquidity_penalty"]), table


def save_outputs(
    args: argparse.Namespace,
    summaries: list[dict],
    rankics: list[pd.DataFrame],
    portfolios: list[pd.DataFrame],
    risks: list[pd.DataFrame],
    regimes: list[pd.DataFrame],
) -> None:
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
    selected_symbols, sample_label, metadata = select_symbols(data_path, manifest_path, args)
    print(f"P48 sample {sample_label}: selected {len(selected_symbols)} symbols", flush=True)

    summaries: list[dict] = []
    rankics: list[pd.DataFrame] = []
    portfolios: list[pd.DataFrame] = []
    risks: list[pd.DataFrame] = []
    regimes: list[pd.DataFrame] = []

    for spec in rolling_windows(args.max_windows):
        for horizon in args.horizons:
            print(f"P48 {spec['window_id']} h{horizon}: building low-memory split frames", flush=True)
            train, val, test, feature_cols, feature_cols_risk, split_stats = build_window_horizon_frames(
                data_path,
                selected_symbols,
                metadata,
                sample_label,
                spec,
                horizon,
                args,
            )
            train = cap_rows(train, args.max_train_rows, args.seed + horizon)
            if train.empty or val.empty or test.empty:
                print(f"P48 {spec['window_id']} h{horizon}: empty split skipped {split_stats}", flush=True)
                continue
            print(
                f"P48 {spec['window_id']} h{horizon}: train={len(train)} val={len(val)} test={len(test)}",
                flush=True,
            )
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
            val_eval["risk_guarded_calibrated_score"] = val_eval["risk_weighted_hgb_score"] * (
                1.0 - guard_shrinkage * val_eval["risk_score"]
            )
            liquidity_shrinkage, liquidity_penalty, _ = select_liquidity_guard(
                val_eval,
                "risk_weighted_hgb_score",
                "risk_guarded_calibrated_score",
                args,
            )
            test_eval["risk_guarded_calibrated_score"] = test_eval["risk_weighted_hgb_score"] * (
                1.0 - guard_shrinkage * test_eval["risk_score"]
            )
            test_eval["liquidity_guarded_calibrated_score"] = liquidity_guarded_score(
                test_eval,
                "risk_weighted_hgb_score",
                liquidity_shrinkage,
                liquidity_penalty,
            )

            window_rankics: list[pd.DataFrame] = []
            window_portfolios: list[pd.DataFrame] = []
            for score_col, model_name in [
                ("global_hgb_score", "global_hgb"),
                ("risk_weighted_hgb_score", "risk_weighted_hgb"),
                ("risk_guarded_calibrated_score", "risk_guarded_calibrated"),
                ("liquidity_guarded_calibrated_score", "liquidity_guarded_calibrated"),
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
                if model_name == "risk_guarded_calibrated":
                    summary["selected_guard_shrinkage"] = guard_shrinkage
                    summary["selected_liquidity_penalty"] = np.nan
                elif model_name == "liquidity_guarded_calibrated":
                    summary["selected_guard_shrinkage"] = liquidity_shrinkage
                    summary["selected_liquidity_penalty"] = liquidity_penalty
                else:
                    summary["selected_guard_shrinkage"] = np.nan
                    summary["selected_liquidity_penalty"] = np.nan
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
            print(
                "P48 "
                f"{spec['window_id']} h{horizon}: saved partial "
                f"guard_shrinkage={guard_shrinkage:.2f} "
                f"liquidity_guard=({liquidity_shrinkage:.2f},{liquidity_penalty:.2f})",
                flush=True,
            )

    save_outputs(args, summaries, rankics, portfolios, risks, regimes)
    print(f"Saved summary: {args.summary_output}", flush=True)
    if summaries:
        print(pd.DataFrame(summaries).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
