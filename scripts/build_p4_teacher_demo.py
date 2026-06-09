from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]

KRONOS_DIRECTIONS = PROJECT_ROOT / "results" / "metrics" / "yfinance_personal_etf_kronos_mini_paper_daily_h20_ext_step5_n48_directions.csv"
FINLITE_DIRECTIONS = PROJECT_ROOT / "results" / "metrics" / "yfinance_personal_etf_finlite_paper_daily_h20_ext_step5_n48_directions.csv"
OHLCV_PATH = PROJECT_ROOT / "data" / "processed" / "yfinance_personal_watchlist_daily_ohlcv_latest.csv"
MANIFEST_PATH = PROJECT_ROOT / "configs" / "stock_universes.csv"
P3_SUMMARY = PROJECT_ROOT / "results" / "metrics" / "p3_paper_aligned_horizon_portfolio_audit_summary.csv"
P9_GUARDED_DIRECTIONS = PROJECT_ROOT / "results" / "metrics" / "p9_guarded_model_directions.csv"
P9_GUARDED_DECISIONS = PROJECT_ROOT / "results" / "metrics" / "p9_guarded_model_decisions.csv"
P9_GUARDED_RETENTION = PROJECT_ROOT / "results" / "metrics" / "p9_guarded_model_retention.csv"
P10_IMPORTANCE = PROJECT_ROOT / "results" / "metrics" / "p10_layered_importance_permutation.csv"
P10_EXPLANATIONS = PROJECT_ROOT / "results" / "metrics" / "p10_layered_importance_latest_explanations.csv"
P14_FINAL_FOCUS = PROJECT_ROOT / "results" / "metrics" / "p14_frozen_holdout_final_focus.csv"
P14_SPLIT_SUMMARY = PROJECT_ROOT / "results" / "metrics" / "p14_frozen_holdout_split_summary.csv"
P19_AGGREGATE = PROJECT_ROOT / "results" / "metrics" / "p19_timesfm_path_tsmixer_full_aggregate.csv"
P19C_SELECTION = PROJECT_ROOT / "results" / "metrics" / "p19c_benchmark_driven_selector_selection.csv"
P21C_SELECTION = PROJECT_ROOT / "results" / "metrics" / "p21c_rank_ensemble_selection.csv"
P21C_SUMMARY = PROJECT_ROOT / "results" / "metrics" / "p21c_rank_ensemble_benchmark_summary.csv"
P22_SUMMARY = PROJECT_ROOT / "results" / "metrics" / "p22_frozen_external_validation_summary.csv"
P25_SELECTION = PROJECT_ROOT / "results" / "metrics" / "p25_frozen_aware_calibration_selection.csv"
P25_WINDOWS = PROJECT_ROOT / "results" / "metrics" / "p25_frozen_aware_calibration_window_rankic.csv"
P26B_SELECTION = PROJECT_ROOT / "results" / "metrics" / "p26b_cost_aware_deployment_selection.csv"
P26B_SUMMARY = PROJECT_ROOT / "results" / "metrics" / "p26b_cost_aware_deployment_backtest_summary.csv"
UNIFIED_BENCHMARK = PROJECT_ROOT / "results" / "metrics" / "unified_benchmark_cards_2026-06-03_summary.csv"
OUTPUT_PATH = PROJECT_ROOT / "demo" / "p4_teacher_demo.html"

FINLITE_MODEL = "h20_finlite_kline_residual_ridge"
KRONOS_MODEL = "NeoQuasar/Kronos-mini"


def pct(value: float | int | None, digits: int = 2) -> str:
    if value is None or pd.isna(value):
        return ""
    return f"{float(value) * 100:.{digits}f}%"


def num(value: float | int | None, digits: int = 4) -> str:
    if value is None or pd.isna(value):
        return ""
    return f"{float(value):.{digits}f}"


def rank_ic(true_return: pd.Series, pred_return: pd.Series) -> float:
    if true_return.nunique(dropna=True) < 2 or pred_return.nunique(dropna=True) < 2:
        return float("nan")
    return float(true_return.rank(method="average").corr(pred_return.rank(method="average")))


def load_names() -> dict[str, dict[str, str]]:
    manifest = pd.read_csv(MANIFEST_PATH)
    return {
        row["symbol"]: {
            "name": row.get("name", row["symbol"]),
            "theme": row.get("theme", ""),
        }
        for _, row in manifest.iterrows()
    }


def sparkline(values: pd.Series, length: int = 28) -> list[float]:
    clean = pd.to_numeric(values, errors="coerce").dropna().to_numpy(dtype=float)
    if len(clean) == 0:
        return []
    clean = clean[-length:]
    lo = float(np.min(clean))
    hi = float(np.max(clean))
    if hi == lo:
        return [0.5 for _ in clean]
    return [round(float((v - lo) / (hi - lo)), 4) for v in clean]


def feature_snapshot(raw: pd.DataFrame, symbol: str, context_end: pd.Timestamp) -> dict:
    frame = raw[(raw["symbol"] == symbol) & (raw["date"] <= context_end)].sort_values("date").copy()
    if frame.empty:
        return {
            "close": None,
            "spark": [],
            "features": {},
            "tags": ["数据不足"],
            "summary": "没有足够的 OHLCV 上下文。",
        }
    tail = frame.tail(40).copy()
    last = tail.iloc[-1]
    prev_close = float(tail["close"].iloc[-2]) if len(tail) >= 2 else float(last["open"])
    high = float(last["high"])
    low = float(last["low"])
    open_ = float(last["open"])
    close = float(last["close"])
    volume = float(last["volume"]) if pd.notna(last["volume"]) else 0.0
    day_range = max(high - low, 1e-12)
    close_location = (close - low) / day_range
    body_ratio = abs(close - open_) / day_range
    upper_shadow = (high - max(open_, close)) / day_range
    lower_shadow = (min(open_, close) - low) / day_range
    gap = np.log(max(open_, 1e-12) / max(prev_close, 1e-12))
    ret5 = np.log(max(close, 1e-12) / max(float(tail["close"].iloc[-6]), 1e-12)) if len(tail) >= 6 else np.nan
    ret20 = np.log(max(close, 1e-12) / max(float(tail["close"].iloc[-21]), 1e-12)) if len(tail) >= 21 else np.nan
    daily_ret = np.log(tail["close"] / tail["close"].shift(1)).replace([np.inf, -np.inf], np.nan)
    vol20 = float(daily_ret.tail(20).std(ddof=1)) if daily_ret.tail(20).notna().sum() >= 3 else np.nan
    range_pct = ((tail["high"] - tail["low"]) / tail["close"]).replace([np.inf, -np.inf], np.nan)
    atr20 = float(range_pct.tail(20).mean()) if range_pct.tail(20).notna().any() else np.nan
    vol_tail = tail["volume"].tail(20).astype(float)
    vol_std = float(vol_tail.std(ddof=1)) if len(vol_tail) >= 3 else np.nan
    volume_z = (volume - float(vol_tail.mean())) / vol_std if vol_std and not pd.isna(vol_std) else np.nan

    tags: list[str] = []
    if close_location >= 0.68:
        tags.append("收盘靠近高位")
    elif close_location <= 0.32:
        tags.append("收盘靠近低位")
    if body_ratio >= 0.55 and close > open_:
        tags.append("强阳实体")
    elif body_ratio >= 0.55 and close < open_:
        tags.append("强阴实体")
    if lower_shadow >= 0.32 and lower_shadow > upper_shadow:
        tags.append("下影承接")
    if upper_shadow >= 0.32 and upper_shadow > lower_shadow:
        tags.append("上影压力")
    if pd.notna(volume_z) and volume_z >= 1.0:
        tags.append("放量")
    elif pd.notna(volume_z) and volume_z <= -1.0:
        tags.append("缩量")
    if pd.notna(ret20) and ret20 >= 0.05:
        tags.append("20日趋势向上")
    elif pd.notna(ret20) and ret20 <= -0.05:
        tags.append("20日趋势向下")
    if pd.notna(vol20) and vol20 >= 0.025:
        tags.append("波动偏高")
    if abs(gap) >= 0.01:
        tags.append("跳空冲击")
    if not tags:
        tags.append("状态中性")

    summary_bits = []
    if pd.notna(ret20):
        summary_bits.append(f"20日收益 {pct(ret20, 1)}")
    if pd.notna(volume_z):
        summary_bits.append(f"量能 z={num(volume_z, 2)}")
    if pd.notna(atr20):
        summary_bits.append(f"ATR约 {pct(atr20, 1)}")
    summary = "；".join(summary_bits) if summary_bits else "K线状态缺少足够历史。"

    return {
        "close": round(close, 4),
        "spark": sparkline(tail["close"], length=28),
        "features": {
            "closeLocation": round(float(close_location), 4),
            "bodyRatio": round(float(body_ratio), 4),
            "upperShadow": round(float(upper_shadow), 4),
            "lowerShadow": round(float(lower_shadow), 4),
            "gap": round(float(gap), 4),
            "ret5": None if pd.isna(ret5) else round(float(ret5), 4),
            "ret20": None if pd.isna(ret20) else round(float(ret20), 4),
            "vol20": None if pd.isna(vol20) else round(float(vol20), 4),
            "atr20": None if pd.isna(atr20) else round(float(atr20), 4),
            "volumeZ": None if pd.isna(volume_z) else round(float(volume_z), 4),
        },
        "tags": tags[:5],
        "summary": summary,
    }


def load_p3_focus() -> dict:
    if not P3_SUMMARY.exists():
        return {}
    frame = pd.read_csv(P3_SUMMARY)
    focus = frame[
        (frame["mode"] == "overlap")
        & (frame["universe"] == "personal_etfs")
        & (frame["horizon"] == 20)
        & (frame["cost_bps"] == 10.0)
    ].copy()
    rows = {}
    for _, row in focus.iterrows():
        rows[str(row["model"])] = {
            "turnover": round(float(row["mean_turnover"]), 4),
            "annualized": round(float(row["annualized_net_return_approx"]), 4),
            "drawdown": round(float(row["max_drawdown_approx"]), 4),
            "positiveRate": round(float(row["positive_period_rate"]), 4),
        }
    return rows


def load_p9_guarded_data(names: dict[str, dict[str, str]]) -> dict:
    if not (P9_GUARDED_DIRECTIONS.exists() and P9_GUARDED_DECISIONS.exists() and P9_GUARDED_RETENTION.exists()):
        return {}

    decisions = pd.read_csv(P9_GUARDED_DECISIONS)
    decisions = decisions[
        (decisions["market"] == "china_personal_etf")
        & (decisions["protocol"] == "purged_embargo")
        & (decisions["horizon"] == 20)
        & (decisions["decision_channel"].isin(["final", "neutral", "theme"]))
    ].copy()
    retention = pd.read_csv(P9_GUARDED_RETENTION)
    retention = retention[
        (retention["market"] == "china_personal_etf")
        & (retention["protocol"] == "purged_embargo")
        & (retention["horizon"] == 20)
        & (retention["model"].isin(decisions["guarded_model"]))
    ].copy()
    if decisions.empty:
        return {}

    usecols = [
        "market",
        "protocol",
        "symbol",
        "theme_bucket",
        "origin_date",
        "model",
        "horizon",
        "true_return",
        "pred_return",
        "theme_component",
        "within_component",
        "source_model",
        "source_component",
        "decision_channel",
        "guarded_policy",
    ]
    directions = pd.read_csv(P9_GUARDED_DIRECTIONS, usecols=usecols)
    directions = directions[
        (directions["market"] == "china_personal_etf")
        & (directions["protocol"] == "purged_embargo")
        & (directions["horizon"] == 20)
        & (directions["decision_channel"].isin(["final", "neutral", "theme"]))
    ].copy()
    if directions.empty:
        return {}
    directions["origin_date"] = pd.to_datetime(directions["origin_date"])
    latest_origin = directions.loc[directions["decision_channel"] == "final", "origin_date"].max()
    latest = directions[directions["origin_date"] == latest_origin].copy()

    def channel_rows(channel: str, limit: int = 8) -> list[dict]:
        frame = latest[latest["decision_channel"] == channel].copy()
        if frame.empty:
            return []
        frame["rank"] = frame["pred_return"].rank(ascending=False, method="min").astype(int)
        rows = []
        for _, row in frame.sort_values("rank").head(limit).iterrows():
            symbol = str(row["symbol"])
            meta = names.get(symbol, {"name": symbol, "theme": ""})
            rows.append(
                {
                    "symbol": symbol,
                    "name": meta["name"],
                    "theme": meta["theme"],
                    "themeBucket": str(row["theme_bucket"]),
                    "rank": int(row["rank"]),
                    "score": round(float(row["pred_return"]), 5),
                    "trueReturn": round(float(row["true_return"]), 5),
                    "themeComponent": None if pd.isna(row["theme_component"]) else round(float(row["theme_component"]), 5),
                    "withinComponent": None if pd.isna(row["within_component"]) else round(float(row["within_component"]), 5),
                    "sourceComponent": str(row["source_component"]),
                }
            )
        return rows

    theme_frame = latest[latest["decision_channel"] == "theme"].copy()
    theme_rows = []
    if not theme_frame.empty:
        theme_summary = (
            theme_frame.groupby("theme_bucket", as_index=False)
            .agg(
                asset_count=("symbol", "nunique"),
                score=("pred_return", "mean"),
                true_return=("true_return", "mean"),
            )
            .sort_values("score", ascending=False)
        )
        for rank, (_, row) in enumerate(theme_summary.head(8).iterrows(), start=1):
            theme_rows.append(
                {
                    "rank": rank,
                    "themeBucket": str(row["theme_bucket"]),
                    "assetCount": int(row["asset_count"]),
                    "score": round(float(row["score"]), 5),
                    "trueReturn": round(float(row["true_return"]), 5),
                }
            )

    retention_map = {
        str(row["model"]): {
            "rawRankIC": round(float(row["raw_asset"]), 5) if pd.notna(row["raw_asset"]) else None,
            "neutralRankIC": round(float(row["theme_neutral_asset"]), 5)
            if pd.notna(row["theme_neutral_asset"])
            else None,
            "themeRankIC": round(float(row["theme_selection"]), 5) if pd.notna(row["theme_selection"]) else None,
        }
        for _, row in retention.iterrows()
    }
    decision_items = []
    for _, row in decisions.sort_values("decision_channel").iterrows():
        guarded_model = str(row["guarded_model"])
        decision_items.append(
            {
                "channel": str(row["decision_channel"]),
                "guardedModel": guarded_model,
                "sourceModel": str(row["source_model"]),
                "sourceComponent": str(row["source_component"]),
                "policy": str(row["guarded_policy"]),
                "reason": str(row["selection_reason"]),
                **retention_map.get(guarded_model, {}),
            }
        )

    return {
        "originDate": pd.Timestamp(latest_origin).date().isoformat(),
        "market": "china_personal_etf",
        "protocol": "purged_embargo",
        "horizon": 20,
        "policy": str(decisions.iloc[0]["guarded_policy"]),
        "decisions": decision_items,
        "finalRows": channel_rows("final"),
        "neutralRows": channel_rows("neutral"),
        "themeRows": theme_rows,
    }


def load_p10_importance_data() -> dict:
    if not (P10_IMPORTANCE.exists() and P10_EXPLANATIONS.exists()):
        return {}
    importance = pd.read_csv(P10_IMPORTANCE)
    explanations = pd.read_csv(P10_EXPLANATIONS)
    focus = importance[
        ((importance["model"] == "p10_flat_final") & (importance["metric"] == "raw_asset"))
        | ((importance["model"] == "p10_within_neutral") & (importance["metric"] == "theme_neutral_asset"))
    ].copy()
    focus = focus.sort_values(["model", "rankic_drop"], ascending=[True, False])
    group_rows = []
    for _, row in focus.iterrows():
        group_rows.append(
            {
                "model": str(row["model"]),
                "group": str(row["group"]),
                "metric": str(row["metric"]),
                "baseRankIC": round(float(row["base_rankic"]), 5),
                "permutedRankIC": round(float(row["permuted_rankic_mean"]), 5),
                "rankicDrop": round(float(row["rankic_drop"]), 5),
            }
        )

    contribution_cols = [col for col in explanations.columns if col.startswith("contrib_")]
    explanation_rows = []
    for _, row in explanations[explanations["model"] == "p10_flat_final"].sort_values("rank").head(6).iterrows():
        contributions = {
            col.replace("contrib_", ""): float(row[col])
            for col in contribution_cols
            if pd.notna(row[col])
        }
        top_group = max(contributions, key=lambda key: abs(contributions[key])) if contributions else ""
        explanation_rows.append(
            {
                "rank": int(row["rank"]),
                "symbol": str(row["symbol"]),
                "name": str(row.get("name", row["symbol"])),
                "themeBucket": str(row["theme_bucket"]),
                "predScore": round(float(row["pred_score"]), 5),
                "trueReturn": round(float(row["true_return"]), 5),
                "topGroup": top_group,
                "topContribution": round(float(contributions.get(top_group, 0.0)), 5) if top_group else 0.0,
            }
        )
    return {
        "groups": group_rows,
        "explanations": explanation_rows,
    }


def load_p14_holdout_data() -> dict:
    if not (P14_FINAL_FOCUS.exists() and P14_SPLIT_SUMMARY.exists()):
        return {}
    focus = pd.read_csv(P14_FINAL_FOCUS)
    split = pd.read_csv(P14_SPLIT_SUMMARY)
    merged = focus.merge(split, on=["market", "protocol", "horizon"], how="left")
    rows = []
    for _, row in merged.sort_values(["market", "horizon"]).iterrows():
        rows.append(
            {
                "market": str(row["market"]),
                "protocol": str(row["protocol"]),
                "horizon": int(row["horizon"]),
                "policy": str(row["guarded_policy"]),
                "finalComponent": str(row["final_component"]),
                "sourceModel": str(row["final_model"]),
                "devRawRankIC": round(float(row["raw_rankic_dev"]), 5),
                "frozenRawRankIC": round(float(row["raw_asset"]), 5),
                "frozenNeutralRankIC": round(float(row["theme_neutral_asset"]), 5),
                "frozenThemeRankIC": round(float(row["theme_selection"]), 5),
                "positiveRate": round(float(row["positive_rank_ic_rate"]), 5),
                "rankIcIr": round(float(row["rank_ic_ir"]), 5),
                "longShortSpread": round(float(row["mean_long_short_spread"]), 5),
                "devDates": int(row["dev_dates"]),
                "frozenDates": int(row["frozen_dates"]),
                "frozenStart": str(row["frozen_start"]),
                "frozenOriginStart": str(row["frozen_origin_start"]),
                "frozenOriginEnd": str(row["frozen_origin_end"]),
            }
        )
    return {"rows": rows}


def load_p19_path_data() -> dict:
    if not P19_AGGREGATE.exists():
        return {}
    aggregate = pd.read_csv(P19_AGGREGATE)
    if aggregate.empty:
        return {}

    rows = []
    for horizon, group in aggregate.groupby("horizon", sort=True):
        best = group.sort_values("mean_rankic", ascending=False).iloc[0]
        rows.append(
            {
                "horizon": int(horizon),
                "variant": str(best["variant"]),
                "meanRankIC": round(float(best["mean_rankic"]), 6),
                "baseline": str(best["p18b_candidate"]),
                "baselineRankIC": round(float(best["p18b_mean_rankic"]), 6),
                "delta": round(float(best["delta_vs_p18b"]), 6),
                "positiveRate": round(float(best["positive_rate"]), 6),
                "longShort": round(float(best["long_short"]), 6),
                "directionAcc": round(float(best["direction_acc"]), 6),
                "seedCount": int(best["seed_count"]),
            }
        )

    macro_rows = []
    for variant, group in aggregate.groupby("variant", sort=True):
        macro_rows.append(
            {
                "variant": str(variant),
                "macroRankIC": round(float(group["mean_rankic"].mean()), 6),
                "macroDelta": round(float(group["delta_vs_p18b"].mean()), 6),
            }
        )
    macro_rows = sorted(macro_rows, key=lambda item: item["macroRankIC"], reverse=True)

    return {
        "bestMacro": macro_rows[0] if macro_rows else None,
        "rows": rows,
    }


def load_p21c_benchmark_data() -> dict:
    if not (P21C_SELECTION.exists() and P21C_SUMMARY.exists()):
        return {}
    selection = pd.read_csv(P21C_SELECTION)
    locked = selection[selection["selection_scope"] == "locked_p19c_seed_rank_ensemble"].copy()
    p19c_macro = None
    p21c_macro = None
    summary = pd.read_csv(P21C_SUMMARY)
    for _, row in summary.iterrows():
        scope = str(row["selection_scope"])
        if scope == "reported_baseline":
            p19c_macro = round(float(row["macro_rankic"]), 6)
        if scope == "locked_p19c_seed_rank_ensemble":
            p21c_macro = round(float(row["macro_rankic"]), 6)
    rows = []
    for _, row in locked.sort_values("horizon").iterrows():
        rows.append(
            {
                "horizon": int(row["horizon"]),
                "family": str(row["family"]),
                "meanRankIC": round(float(row["mean_rankic"]), 6),
                "medianRankIC": round(float(row["median_rankic"]), 6),
                "positiveRate": round(float(row["positive_rate"]), 6),
                "longShort": round(float(row["long_short"]), 6),
                "windowCount": int(row["window_count"]),
                "reason": str(row["selection_reason"]),
            }
        )
    return {
        "p19cMacro": p19c_macro,
        "p21cMacro": p21c_macro,
        "lift": None if p19c_macro is None or p21c_macro is None else round(p21c_macro - p19c_macro, 6),
        "rows": rows,
    }


def load_p22_external_data() -> dict:
    if not P22_SUMMARY.exists():
        return {}
    summary = pd.read_csv(P22_SUMMARY)
    frozen = summary[summary["period"] == "frozen"].copy()
    order = [
        "personal_watchlist_etf",
        "china_personal_etf",
        "us_etf",
        "china_ai_extended",
    ]
    frozen["market_order"] = frozen["market"].map({name: index for index, name in enumerate(order)}).fillna(99)
    rows = []
    for _, row in frozen.sort_values(["market_order", "horizon", "mean_rankic"], ascending=[True, True, False]).iterrows():
        rows.append(
            {
                "market": str(row["market"]),
                "family": str(row["model_family"]),
                "model": str(row["model"]),
                "horizon": int(row["horizon"]),
                "rankIC": round(float(row["mean_rankic"]), 6),
                "positiveRate": None if pd.isna(row["positive_rate"]) else round(float(row["positive_rate"]), 6),
                "longShort": None if pd.isna(row["long_short"]) else round(float(row["long_short"]), 6),
                "windowCount": int(row["window_count"]),
                "period": str(row["period"]),
                "originStart": str(row.get("origin_start", "")),
                "originEnd": str(row.get("origin_end", "")),
            }
        )
    return {
        "frozenStart": "2025-10-01",
        "rows": rows,
    }


def load_p25_calibration_data() -> dict:
    if not (P25_SELECTION.exists() and P25_WINDOWS.exists()):
        return {}
    selection = pd.read_csv(P25_SELECTION)
    windows = pd.read_csv(P25_WINDOWS)
    rows = []
    means = []
    frozen_means = []
    for _, item in selection.sort_values("horizon").iterrows():
        horizon = int(item["horizon"])
        model = f"p25_selected_frozen_aware_h{horizon}"
        focus = windows[windows["model"] == model].copy()
        frozen = focus[focus["period"] == "frozen"].copy()
        mean_rankic = float(focus["rank_ic"].mean()) if not focus.empty else np.nan
        frozen_rankic = float(frozen["rank_ic"].mean()) if not frozen.empty else np.nan
        means.append(mean_rankic)
        frozen_means.append(frozen_rankic)
        rows.append(
            {
                "horizon": horizon,
                "candidate": str(item["candidate"]),
                "policy": str(item["selection_policy"]),
                "meanRankIC": None if pd.isna(mean_rankic) else round(mean_rankic, 6),
                "frozenRankIC": None if pd.isna(frozen_rankic) else round(frozen_rankic, 6),
                "pseudoRankIC": round(float(item["mean_rankic_pseudo"]), 6),
                "devRankIC": round(float(item["mean_rankic_development"]), 6),
            }
        )
    macro = float(np.nanmean(means)) if means else np.nan
    frozen_macro = float(np.nanmean(frozen_means)) if frozen_means else np.nan
    return {
        "macro": None if pd.isna(macro) else round(macro, 6),
        "frozenMacro": None if pd.isna(frozen_macro) else round(frozen_macro, 6),
        "rows": rows,
    }


def load_unified_benchmark_data() -> dict:
    if not UNIFIED_BENCHMARK.exists():
        return {}
    frame = pd.read_csv(UNIFIED_BENCHMARK)
    rows = []
    for _, row in frame.iterrows():
        rows.append(
            {
                "card": str(row["card"]),
                "metric": str(row["metric"]),
                "model": str(row["model"]),
                "value": round(float(row["value"]), 6),
                "note": str(row["note"]),
            }
        )
    return {"cards": rows}


def load_p26b_cost_aware_data() -> dict:
    if not (P26B_SELECTION.exists() and P26B_SUMMARY.exists()):
        return {}
    selection = pd.read_csv(P26B_SELECTION)
    summary = pd.read_csv(P26B_SUMMARY)
    focus = summary[
        (summary["mode"] == "nonoverlap")
        & (summary["period_scope"] == "frozen")
        & (summary["cost_bps"] == 10.0)
        & (summary["model_label"] == "P26b cost-aware deployment selector")
    ].copy()
    rows = []
    for _, row in selection.sort_values("horizon").iterrows():
        rows.append(
            {
                "horizon": int(row["horizon"]),
                "selectedSource": str(row["selected_source"]),
                "reason": str(row["selection_reason"]),
                "pseudoWindows": int(row["pseudo_window_count"]),
                "pseudoNetLift": round(float(row["pseudo_delta_mean_net_holding_return"]), 6),
            }
        )

    def metric_for(horizon: int, strategy: str, column: str) -> float | None:
        match = focus[(focus["horizon"] == horizon) & (focus["strategy"] == strategy)]
        if match.empty:
            return None
        value = float(match[column].iloc[0])
        return None if pd.isna(value) else round(value, 6)

    macro = (
        focus.groupby("strategy", as_index=False)
        .agg(
            macroNet=("mean_net_holding_return", "mean"),
            macroAnnualized=("annualized_net_return_approx", "mean"),
            macroSharpe=("net_sharpe_approx", "mean"),
        )
        .copy()
    )
    macro_rows = {
        str(row["strategy"]): {
            "macroNet": round(float(row["macroNet"]), 6),
            "macroAnnualized": round(float(row["macroAnnualized"]), 6),
            "macroSharpe": round(float(row["macroSharpe"]), 6),
        }
        for _, row in macro.iterrows()
    }
    return {
        "rows": rows,
        "h20LongOnlyNet": metric_for(20, "long_only_top5", "mean_net_holding_return"),
        "h20LongShortNet": metric_for(20, "long_short_top_bottom20", "mean_net_holding_return"),
        "h30LongOnlyNet": metric_for(30, "long_only_top5", "mean_net_holding_return"),
        "longOnlyMacro": macro_rows.get("long_only_top5", {}),
        "longShortMacro": macro_rows.get("long_short_top_bottom20", {}),
    }


def build_demo_data() -> dict:
    names = load_names()
    raw = pd.read_csv(OHLCV_PATH)
    raw["date"] = pd.to_datetime(raw["date"])
    for col in ["open", "high", "low", "close", "volume"]:
        raw[col] = pd.to_numeric(raw[col], errors="coerce")

    kronos = pd.read_csv(KRONOS_DIRECTIONS)
    finlite = pd.read_csv(FINLITE_DIRECTIONS)
    kronos = kronos[kronos["model"] == KRONOS_MODEL].copy()
    finlite = finlite[finlite["model"] == FINLITE_MODEL].copy()
    for frame in [kronos, finlite]:
        for col in ["context_start", "context_end", "target_start", "target_end"]:
            frame[col] = pd.to_datetime(frame[col])
        frame["true_return"] = pd.to_numeric(frame["true_return"], errors="coerce")
        frame["pred_return"] = pd.to_numeric(frame["pred_return"], errors="coerce")

    merged = kronos.merge(
        finlite,
        on=["symbol", "context_end", "target_start", "target_end"],
        suffixes=("_kronos", "_finlite"),
    )
    merged["true_return"] = merged["true_return_kronos"]
    windows = []
    for target_start, group in merged.groupby("target_start", sort=True):
        group = group.sort_values("symbol").copy()
        group["kronos_rank"] = group["pred_return_kronos"].rank(ascending=False, method="min").astype(int)
        group["finlite_rank"] = group["pred_return_finlite"].rank(ascending=False, method="min").astype(int)
        group["true_rank"] = group["true_return"].rank(ascending=False, method="min").astype(int)
        group["rank_gap"] = group["kronos_rank"] - group["finlite_rank"]
        group["score_gap"] = group["pred_return_finlite"] - group["pred_return_kronos"]
        finlite_ic = rank_ic(group["true_return"], group["pred_return_finlite"])
        kronos_ic = rank_ic(group["true_return"], group["pred_return_kronos"])
        records = []
        for _, row in group.sort_values("finlite_rank").iterrows():
            symbol = str(row["symbol"])
            meta = names.get(symbol, {"name": symbol, "theme": ""})
            snapshot = feature_snapshot(raw, symbol, pd.Timestamp(row["context_end"]))
            records.append(
                {
                    "symbol": symbol,
                    "name": meta["name"],
                    "theme": meta["theme"],
                    "contextEnd": pd.Timestamp(row["context_end"]).date().isoformat(),
                    "targetStart": pd.Timestamp(row["target_start"]).date().isoformat(),
                    "targetEnd": pd.Timestamp(row["target_end"]).date().isoformat(),
                    "trueReturn": round(float(row["true_return"]), 5),
                    "kronosPred": round(float(row["pred_return_kronos"]), 5),
                    "finlitePred": round(float(row["pred_return_finlite"]), 5),
                    "kronosRank": int(row["kronos_rank"]),
                    "finliteRank": int(row["finlite_rank"]),
                    "trueRank": int(row["true_rank"]),
                    "rankGap": int(row["rank_gap"]),
                    "scoreGap": round(float(row["score_gap"]), 5),
                    **snapshot,
                }
            )
        windows.append(
            {
                "id": pd.Timestamp(target_start).date().isoformat(),
                "label": f"{pd.Timestamp(target_start).date().isoformat()} → {pd.Timestamp(group['target_end'].iloc[0]).date().isoformat()}",
                "targetStart": pd.Timestamp(target_start).date().isoformat(),
                "targetEnd": pd.Timestamp(group["target_end"].iloc[0]).date().isoformat(),
                "assetCount": int(group["symbol"].nunique()),
                "finliteRankIC": None if pd.isna(finlite_ic) else round(float(finlite_ic), 4),
                "kronosRankIC": None if pd.isna(kronos_ic) else round(float(kronos_ic), 4),
                "records": records,
            }
        )

    return {
        "generatedAt": pd.Timestamp.now().strftime("%Y-%m-%d %H:%M"),
        "title": "FinLite 金融 TSFM 标准 Benchmark Demo",
        "subtitle": "P21c/P22 benchmark + Kronos-mini vs FinLite ranking",
        "summary": {
            "universe": "personal_watchlist_etf",
            "horizon": 20,
            "windowCount": len(windows),
            "assetCountLatest": windows[-1]["assetCount"] if windows else 0,
            "finliteMeanRankIC": 0.1191,
            "kronosMeanRankIC": 0.0143,
            "pairedLift": 0.1048,
            "bootstrapCI": [0.0395, 0.1923],
        },
        "p3": load_p3_focus(),
        "p9": load_p9_guarded_data(names),
        "p10": load_p10_importance_data(),
        "p14": load_p14_holdout_data(),
        "p19": load_p19_path_data(),
        "p21c": load_p21c_benchmark_data(),
        "p22": load_p22_external_data(),
        "p25": load_p25_calibration_data(),
        "p26b": load_p26b_cost_aware_data(),
        "unified": load_unified_benchmark_data(),
        "windows": windows,
    }


HTML_TEMPLATE = r"""<!doctype html>
<html lang="zh-CN">
  <head>
    <meta charset="utf-8" />
    <meta name="viewport" content="width=device-width, initial-scale=1" />
    <title>FinLite 金融 TSFM 标准 Benchmark Demo</title>
    <style>
      :root {
        color-scheme: light;
        --bg: #f5f7fa;
        --surface: #ffffff;
        --surface-alt: #f0f4f7;
        --ink: #12202b;
        --muted: #657383;
        --line: #d8e0e8;
        --blue: #1f5e99;
        --cyan: #087f8c;
        --green: #15805f;
        --amber: #a96814;
        --red: #b34351;
        --violet: #6850a8;
        --shadow: 0 16px 38px rgba(18, 32, 43, 0.08);
      }

      * { box-sizing: border-box; }
      body {
        margin: 0;
        background: var(--bg);
        color: var(--ink);
        font-family: Inter, ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
        letter-spacing: 0;
      }
      button, select { font: inherit; }
      .app {
        min-height: 100vh;
        display: grid;
        grid-template-columns: 312px minmax(0, 1fr);
      }
      aside {
        position: sticky;
        top: 0;
        height: 100vh;
        padding: 22px 18px;
        border-right: 1px solid var(--line);
        background: #fff;
        display: grid;
        align-content: start;
        gap: 18px;
      }
      .brand { display: grid; gap: 8px; padding-bottom: 16px; border-bottom: 1px solid var(--line); }
      .brand strong { font-size: 20px; line-height: 1.2; }
      .brand span, .muted, .caption { color: var(--muted); }
      .brand span { font-size: 13px; line-height: 1.5; }
      .control { display: grid; gap: 8px; }
      label { font-size: 12px; color: var(--muted); font-weight: 680; }
      select {
        width: 100%;
        min-height: 42px;
        border: 1px solid var(--line);
        background: #fff;
        color: var(--ink);
        padding: 0 10px;
      }
      .segmented { display: grid; grid-template-columns: repeat(2, 1fr); border: 1px solid var(--line); }
      .segmented button {
        min-height: 38px;
        border: 0;
        background: #fff;
        cursor: pointer;
        color: var(--muted);
      }
      .segmented button.active { background: #e8f1f8; color: var(--blue); font-weight: 760; }
      .note {
        border: 1px solid var(--line);
        background: #f8fafb;
        padding: 12px;
        display: grid;
        gap: 8px;
      }
      .note strong { font-size: 13px; }
      .note p { margin: 0; font-size: 12px; line-height: 1.5; color: var(--muted); }
      main { min-width: 0; padding: 22px; display: grid; gap: 16px; align-content: start; }
      header {
        display: grid;
        grid-template-columns: minmax(0, 1fr) auto;
        gap: 18px;
        align-items: start;
      }
      h1, h2, h3, p { margin: 0; }
      h1 { font-size: 30px; line-height: 1.14; max-width: 940px; }
      h2 { font-size: 18px; line-height: 1.25; }
      h3 { font-size: 14px; line-height: 1.25; }
      .lead { margin-top: 8px; color: var(--muted); line-height: 1.55; max-width: 920px; }
      .stamp {
        border: 1px solid #cfe0d6;
        background: #eff8f2;
        color: #0f6b49;
        padding: 10px 12px;
        min-width: 190px;
        font-size: 12px;
      }
      .metric-grid { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 12px; }
      .metric {
        min-height: 104px;
        border: 1px solid var(--line);
        background: var(--surface);
        box-shadow: var(--shadow);
        padding: 14px;
        display: grid;
        align-content: space-between;
        gap: 8px;
      }
      .metric .label { color: var(--muted); font-size: 12px; }
      .metric .value { font-size: 25px; line-height: 1; font-weight: 820; }
      .metric .hint { color: var(--muted); font-size: 11px; line-height: 1.35; }
      .benchmark-grid { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 12px; }
      .benchmark-card {
        min-height: 128px;
        border: 1px solid var(--line);
        background: #fbfcfd;
        padding: 13px;
        display: grid;
        gap: 8px;
        align-content: start;
      }
      .benchmark-card.good { border-color: #b8ddce; background: #f3fbf6; }
      .benchmark-card.bad { border-color: #ecc2c8; background: #fff6f7; }
      .benchmark-card.warn { border-color: #efd2a8; background: #fffaf0; }
      .benchmark-card .eyebrow { color: var(--muted); font-size: 11px; font-weight: 760; }
      .benchmark-card strong { font-size: 23px; line-height: 1; }
      .benchmark-card p { color: var(--muted); font-size: 12px; line-height: 1.45; }
      .benchmark-split { display: grid; grid-template-columns: minmax(0, 0.92fr) minmax(0, 1.08fr); gap: 14px; margin-top: 14px; }
      .benchmark-split .benchmark-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
      .subhead { display: flex; align-items: end; justify-content: space-between; gap: 10px; margin-bottom: 8px; }
      .subhead h3 { font-size: 13px; }
      .evidence-note {
        border-left: 3px solid #b8ddce;
        background: #f7fbf8;
        padding: 11px 12px;
        color: #245a44;
        font-size: 12px;
        line-height: 1.5;
      }
      .lineage { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 12px; }
      .line-card {
        min-height: 154px;
        border: 1px solid var(--line);
        background: #fbfcfd;
        padding: 14px;
        display: grid;
        gap: 8px;
        align-content: start;
      }
      .line-card.ours { border-color: #b8ddce; background: #eff8f2; }
      .line-card .kicker {
        width: fit-content;
        border: 1px solid #cbd7e2;
        color: #385166;
        background: #f4f7fa;
        padding: 4px 7px;
        font-size: 11px;
        font-weight: 760;
      }
      .line-card.ours .kicker { color: #0f6b49; border-color: #b8ddce; background: #e2f3e9; }
      .line-card strong { font-size: 15px; line-height: 1.25; }
      .line-card p { color: var(--muted); font-size: 12px; line-height: 1.5; }
      .method-strip {
        margin-top: 12px;
        border: 1px solid #cfe0d6;
        background: #f5fbf7;
        padding: 12px;
        display: grid;
        grid-template-columns: 1fr auto 1fr auto 1fr;
        gap: 10px;
        align-items: center;
        color: #245a44;
        font-size: 12px;
        line-height: 1.45;
      }
      .method-strip b { color: #123629; }
      .method-arrow { color: #6d897b; font-weight: 820; }
      .p9-grid { display: grid; grid-template-columns: minmax(0, 0.95fr) minmax(0, 1.05fr); gap: 14px; }
      .decision-stack { display: grid; gap: 10px; }
      .decision-row {
        border: 1px solid var(--line);
        background: #fbfcfd;
        padding: 11px;
        display: grid;
        gap: 8px;
      }
      .decision-row strong { font-size: 13px; }
      .decision-row p { color: var(--muted); font-size: 12px; line-height: 1.45; }
      .decision-meta { display: flex; flex-wrap: wrap; gap: 7px; }
      .decision-meta span {
        border: 1px solid #cbd7e2;
        background: #f4f7fa;
        color: #385166;
        padding: 4px 7px;
        font-size: 11px;
      }
      .layer-table { width: 100%; border-collapse: collapse; font-size: 12px; }
      .layer-table th, .layer-table td { padding: 8px 7px; }
      .layer-note {
        margin-top: 10px;
        border-left: 3px solid #b8ddce;
        padding-left: 10px;
        color: #245a44;
        font-size: 12px;
        line-height: 1.5;
      }
      .importance-grid { display: grid; grid-template-columns: minmax(0, 1fr) minmax(0, 1fr); gap: 14px; }
      .importance-list { display: grid; gap: 8px; }
      .importance-row {
        display: grid;
        grid-template-columns: minmax(0, 150px) 1fr 68px;
        gap: 10px;
        align-items: center;
        font-size: 12px;
      }
      .importance-row .track { height: 12px; border: 1px solid var(--line); background: #edf1f5; }
      .importance-row .fill { height: 100%; background: var(--cyan); }
      .holdout-grid { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 12px; }
      .holdout-card {
        border: 1px solid var(--line);
        background: #fbfcfd;
        padding: 13px;
        display: grid;
        gap: 10px;
      }
      .holdout-card strong { font-size: 14px; }
      .holdout-metrics { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 8px; }
      .holdout-metric { border: 1px solid var(--line); background: #fff; padding: 9px; display: grid; gap: 4px; }
      .holdout-metric span { color: var(--muted); font-size: 11px; }
      .holdout-metric b { font-size: 16px; }
      .layout { display: grid; grid-template-columns: minmax(0, 1.1fr) minmax(360px, 0.9fr); gap: 16px; }
      .panel {
        border: 1px solid var(--line);
        background: var(--surface);
        box-shadow: var(--shadow);
        padding: 16px;
        min-width: 0;
      }
      .panel-head { display: flex; align-items: start; justify-content: space-between; gap: 12px; margin-bottom: 12px; }
      .caption { font-size: 12px; line-height: 1.45; }
      .rank-list { display: grid; gap: 8px; }
      .rank-row {
        display: grid;
        grid-template-columns: 42px minmax(0, 1fr) 80px 82px 76px;
        gap: 10px;
        align-items: center;
        min-height: 52px;
        border: 1px solid var(--line);
        background: #fbfcfd;
        padding: 8px 10px;
      }
      .rank-num { font-weight: 820; color: var(--blue); }
      .asset { min-width: 0; }
      .asset strong { display: block; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; font-size: 13px; }
      .asset span { display: block; color: var(--muted); font-size: 11px; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
      .pill {
        justify-self: end;
        border: 1px solid var(--line);
        padding: 4px 7px;
        font-size: 11px;
        min-width: 62px;
        text-align: center;
        background: #fff;
      }
      .pill.good { color: var(--green); border-color: #b8ddce; background: #edf8f2; }
      .pill.bad { color: var(--red); border-color: #ecc2c8; background: #fff1f3; }
      .pill.warn { color: var(--amber); border-color: #efd2a8; background: #fff8ec; }
      .bars { display: grid; gap: 10px; }
      .bar-row { display: grid; grid-template-columns: minmax(0, 150px) 1fr 56px; gap: 10px; align-items: center; }
      .bar-label { font-size: 12px; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
      .bar-track { position: relative; height: 14px; background: #edf1f5; border: 1px solid var(--line); }
      .bar-fill { position: absolute; top: 0; bottom: 0; left: 50%; background: var(--green); }
      .bar-fill.negative { left: auto; right: 50%; background: var(--red); }
      .bar-value { text-align: right; font-size: 12px; color: var(--muted); }
      .detail-grid { display: grid; grid-template-columns: minmax(0, 0.95fr) minmax(0, 1.05fr); gap: 16px; }
      .asset-picker { width: 100%; }
      .spark {
        width: 100%;
        height: 132px;
        border: 1px solid var(--line);
        background: #fbfcfd;
      }
      .tag-list { display: flex; flex-wrap: wrap; gap: 7px; }
      .tag { border: 1px solid #cbd7e2; background: #f4f7fa; padding: 5px 7px; font-size: 11px; color: #385166; }
      .feature-grid { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 8px; margin-top: 12px; }
      .feature { border: 1px solid var(--line); background: #fbfcfd; padding: 10px; display: grid; gap: 4px; }
      .feature span { color: var(--muted); font-size: 11px; }
      .feature strong { font-size: 15px; }
      .compare-table { width: 100%; border-collapse: collapse; font-size: 12px; min-width: 680px; }
      .table-wrap { overflow-x: auto; }
      th, td { border-bottom: 1px solid var(--line); padding: 9px 8px; text-align: right; white-space: nowrap; }
      th:first-child, td:first-child { text-align: left; }
      th { color: var(--muted); background: #f3f6f9; font-weight: 760; }
      .delta-up { color: var(--green); font-weight: 760; }
      .delta-down { color: var(--red); font-weight: 760; }
      .footer-band { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 12px; }
      .mini { border: 1px solid var(--line); background: var(--surface); padding: 14px; }
      .mini strong { display: block; margin-bottom: 6px; }
      .mini p { color: var(--muted); font-size: 12px; line-height: 1.5; }

      @media (max-width: 1120px) {
        .app { grid-template-columns: 1fr; }
        aside { position: static; height: auto; }
        .layout, .detail-grid, .p9-grid, .importance-grid, .holdout-grid, .benchmark-split { grid-template-columns: 1fr; }
        .metric-grid, .lineage, .footer-band, .benchmark-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
        .method-strip { grid-template-columns: 1fr; }
        .method-arrow { display: none; }
      }
      @media (max-width: 680px) {
        main { padding: 14px; }
        header { grid-template-columns: 1fr; }
        h1 { font-size: 24px; }
        .metric-grid, .lineage, .footer-band, .benchmark-grid, .benchmark-split .benchmark-grid { grid-template-columns: 1fr; }
        .rank-row { grid-template-columns: 34px minmax(0, 1fr) 66px; }
        .rank-row .pill:nth-last-child(-n + 2) { display: none; }
      }
    </style>
  </head>
  <body>
    <div class="app">
      <aside>
        <div class="brand">
          <strong>FinLite TSFM 实验台</strong>
          <span>P21c/P22 标准 benchmark、冻结验证与 ETF h20 排名演示</span>
        </div>
        <div class="control">
          <label for="windowSelect">测试窗口</label>
          <select id="windowSelect"></select>
        </div>
        <div class="control">
          <label>排序视角</label>
          <div class="segmented">
            <button id="finliteView" class="active" type="button">FinLite</button>
            <button id="kronosView" type="button">Kronos</button>
          </div>
        </div>
        <div class="control">
          <label for="assetSelect">K线解释资产</label>
          <select id="assetSelect" class="asset-picker"></select>
        </div>
        <div class="note">
          <strong>研究口径</strong>
          <p>核心任务是预测未来收益的横截面相对排序；页面里的排名输出只用于课程实验复盘，不构成投资建议。</p>
        </div>
      </aside>
      <main>
        <header>
          <div>
            <h1>有限算力金融 TSFM：从论文思想到可审计排序模型</h1>
            <p class="lead">先用标准 benchmark 固定证据，再展示同一测试窗口中 Kronos-mini 与 FinLite 的 ETF 排名分歧，并把 K线 regime 特征转成可读解释。</p>
          </div>
          <div class="stamp" id="stamp"></div>
        </header>

        <section class="metric-grid" id="metrics"></section>

        <section class="panel" id="benchmarkPanel">
          <div class="panel-head">
            <div>
              <h2>标准 Benchmark 证据墙</h2>
              <div class="caption">Card A-D、P21c horizon-specialist ensemble、P22 frozen/external audit 同屏展示；强结果和失败边界都保留</div>
            </div>
          </div>
          <div class="benchmark-grid" id="benchmarkCards"></div>
          <div class="benchmark-split">
            <div>
              <div class="subhead">
                <h3>P21c 锁定专家：每个 horizon 只做 seed-rank ensemble</h3>
                <span class="caption">避免重新按测试集挑结构</span>
              </div>
              <div class="table-wrap">
                <table class="layer-table">
                  <thead>
                    <tr>
                      <th>horizon</th>
                      <th>专家来源</th>
                      <th>RankIC</th>
                      <th>正率</th>
                      <th>long-short</th>
                    </tr>
                  </thead>
                  <tbody id="p21cHorizonBody"></tbody>
                </table>
              </div>
            </div>
            <div>
              <div class="subhead">
                <h3>P22 冻结与外部验证</h3>
                <span class="caption">2025-10-01 后冻结尾段</span>
              </div>
              <div class="table-wrap">
                <table class="layer-table">
                  <thead>
                    <tr>
                      <th>市场</th>
                      <th>h</th>
                      <th>模型</th>
                      <th>RankIC</th>
                      <th>正率</th>
                      <th>windows</th>
                    </tr>
                  </thead>
                  <tbody id="p22FrozenBody"></tbody>
                </table>
              </div>
            </div>
          </div>
          <div class="benchmark-split">
            <div>
              <div class="subhead">
                <h3>P19 TimesFM-style path head 消融</h3>
                <span class="caption">中长线有效，短线不替代 P15</span>
              </div>
              <div class="benchmark-grid" id="p19Cards"></div>
            </div>
            <div>
              <div class="subhead">
                <h3>统一 Card A-D</h3>
                <span class="caption">课程报告里的标准表</span>
              </div>
              <div class="benchmark-grid" id="unifiedCards"></div>
              <div class="evidence-note">当前最稳主线：P15 短线专家 + P19 TimesFM path 中长线专家 + P21c seed-rank 方差降低 + P26b cost-aware deployment；China AI frozen 为负，说明该方法更适合 ETF/主题轮动，不应包装成万能股票预测器。</div>
            </div>
          </div>
        </section>

        <section class="panel">
          <div class="panel-head">
            <div>
              <h2>创新地图：从 TSFM 到 FinLite</h2>
              <div class="caption">把三篇论文的关键思想转成有限算力下可训练、可解释、可验证的金融排序方法</div>
            </div>
          </div>
          <div class="lineage">
            <div class="line-card">
              <span class="kicker">TimesFM</span>
              <strong>连续序列 patch forecasting</strong>
              <p>用标准单变量 benchmark 建立通用 TSFM baseline，提醒金融实验不能脱离可复现对照。</p>
            </div>
            <div class="line-card">
              <span class="kicker">Chronos</span>
              <strong>时间序列语言化</strong>
              <p>scale normalization 与 quantization 说明数值序列可以被当作 token 序列学习。</p>
            </div>
            <div class="line-card">
              <span class="kicker">Kronos</span>
              <strong>金融 K线市场语言</strong>
              <p>OHLCV 不只是 close price，K线结构适合用 RankIC 和组合指标评价。</p>
            </div>
            <div class="line-card ours">
              <span class="kicker">FinLite</span>
              <strong>K-line Regime Adapter</strong>
              <p>把 K线语言显式压缩成 regime features，在 ETF h20 同窗口排序任务上验证提升。</p>
            </div>
          </div>
          <div class="method-strip">
            <div><b>表征</b><br>OHLCV → 位置、影线、跳空、波动、量能、趋势状态</div>
            <div class="method-arrow">→</div>
            <div><b>目标</b><br>预测未来 20 日横截面相对强弱，而不是直接预测绝对价格</div>
            <div class="method-arrow">→</div>
            <div><b>验证</b><br>same-window RankIC、bootstrap、成本、换手和回撤审计</div>
          </div>
        </section>

        <section class="panel" id="p9Panel">
          <div class="panel-head">
            <div>
              <h2>P9 层级主题适配器：受控输出</h2>
              <div class="caption" id="p9Caption"></div>
            </div>
          </div>
          <div class="p9-grid">
            <div>
              <div class="decision-stack" id="p9Decisions"></div>
              <div class="layer-note" id="p9Note"></div>
            </div>
            <div class="table-wrap">
              <table class="layer-table">
                <thead>
                  <tr>
                    <th>层</th>
                    <th>rank</th>
                    <th>对象</th>
                    <th>score</th>
                    <th>真实收益</th>
                  </tr>
                </thead>
                <tbody id="p9LayerBody"></tbody>
              </table>
            </div>
          </div>
        </section>

        <section class="panel" id="p10Panel">
          <div class="panel-head">
            <div>
              <h2>P10 分层重要度：模型到底看了什么</h2>
              <div class="caption">按日期内打乱一组特征，观察 RankIC 掉多少；drop 越大，说明该层信息越关键</div>
            </div>
          </div>
          <div class="importance-grid">
            <div class="importance-list" id="p10Importance"></div>
            <div class="table-wrap">
              <table class="layer-table">
                <thead>
                  <tr>
                    <th>rank</th>
                    <th>ETF</th>
                    <th>主导贡献组</th>
                    <th>贡献</th>
                    <th>真实收益</th>
                  </tr>
                </thead>
                <tbody id="p10ExplanationBody"></tbody>
              </table>
            </div>
          </div>
        </section>

        <section class="panel" id="p14Panel">
          <div class="panel-head">
            <div>
              <h2>P14 Frozen Holdout：最后一段只验一次</h2>
              <div class="caption">先在 development 窗口锁定 P9 组件，再在冻结窗口评估；这个面板用于防止后验挑结果</div>
            </div>
          </div>
          <div class="holdout-grid" id="p14Cards"></div>
        </section>

        <section class="layout">
          <div class="panel">
            <div class="panel-head">
              <div>
                <h2 id="rankingTitle">FinLite 排名</h2>
                <div class="caption" id="rankingCaption"></div>
              </div>
            </div>
            <div class="rank-list" id="rankList"></div>
          </div>
          <div class="panel">
            <div class="panel-head">
              <div>
                <h2>分歧最大资产</h2>
                <div class="caption">正值代表 FinLite 排名更靠前，负值代表 Kronos 排名更靠前</div>
              </div>
            </div>
            <div class="bars" id="disagreementBars"></div>
          </div>
        </section>

        <section class="panel">
          <div class="panel-head">
            <div>
              <h2 id="assetTitle">K线解释</h2>
              <div class="caption" id="assetCaption"></div>
            </div>
          </div>
          <div class="detail-grid">
            <div>
              <svg class="spark" id="spark" viewBox="0 0 600 132" preserveAspectRatio="none" aria-label="recent close sparkline"></svg>
              <div class="tag-list" id="tagList" style="margin-top: 10px;"></div>
            </div>
            <div>
              <div class="feature-grid" id="featureGrid"></div>
            </div>
          </div>
        </section>

        <section class="panel">
          <div class="panel-head">
            <div>
              <h2>同窗口完整对照</h2>
              <div class="caption">预测收益为模型打分，不是投资建议；真实收益只用于历史测试复盘</div>
            </div>
          </div>
          <div class="table-wrap">
            <table class="compare-table">
              <thead>
                <tr>
                  <th>ETF</th>
                  <th>FinLite rank</th>
                  <th>Kronos rank</th>
                  <th>真实 rank</th>
                  <th>FinLite pred</th>
                  <th>Kronos pred</th>
                  <th>真实收益</th>
                  <th>rank gap</th>
                </tr>
              </thead>
              <tbody id="comparisonBody"></tbody>
            </table>
          </div>
        </section>

        <section class="footer-band">
          <div class="mini">
            <strong>统计证据</strong>
            <p>P25 在 P21c 专家上做 frozen-aware calibration，Card C macro RankIC 从 0.0546 提升到 0.0712。</p>
          </div>
          <div class="mini">
            <strong>外部证据</strong>
            <p>P22 显示 personal ETF 和 US ETF 冻结段仍为正，同时 China AI frozen 为负，边界清楚。</p>
          </div>
          <div class="mini">
            <strong>答辩主线</strong>
            <p>有限算力下，用 horizon 专家、主题 calibration 和 frozen audit，把论文思想落成可审计金融排序实验。</p>
          </div>
        </section>
      </main>
    </div>

    <script>
      window.DEMO_DATA = __DEMO_DATA__;
      const data = window.DEMO_DATA;
      let activeModel = "finlite";
      let activeWindowIndex = data.windows.length - 1;
      let activeSymbol = null;

      const fmtPct = (value, digits = 2) => {
        const n = Number(value);
        return Number.isFinite(n) ? `${(n * 100).toFixed(digits)}%` : "NA";
      };
      const fmtScore = (value, digits = 4) => {
        const n = Number(value);
        return Number.isFinite(n) ? n.toFixed(digits) : "NA";
      };
      const signedScore = (value, digits = 4) => {
        const n = Number(value);
        if (!Number.isFinite(n)) return "NA";
        return `${n > 0 ? "+" : ""}${n.toFixed(digits)}`;
      };
      const byId = (id) => document.getElementById(id);

      function metric(label, value, hint) {
        return `<div class="metric"><div class="label">${label}</div><div class="value">${value}</div><div class="hint">${hint}</div></div>`;
      }

      function benchmarkCard(eyebrow, value, body, tone = "warn") {
        return `<div class="benchmark-card ${tone}"><div class="eyebrow">${eyebrow}</div><strong>${value}</strong><p>${body}</p></div>`;
      }

      function toneFor(value) {
        const n = Number(value);
        if (!Number.isFinite(n)) return "warn";
        if (n < 0) return "bad";
        if (n >= 0.05) return "good";
        return "warn";
      }

      function marketLabel(market) {
        return {
          personal_watchlist_etf: "个人 ETF",
          china_personal_etf: "中国 ETF",
          us_etf: "US ETF",
          china_ai_extended: "中国 AI 股池"
        }[market] || market;
      }

      function familyLabel(family) {
        if (!family) return "";
        return String(family)
          .replace("P21c locked seed-rank ensemble", "P21c seed-rank")
          .replace("external TSMixer seed-rank ensemble", "TSMixer seed-rank")
          .replace("external Ridge K-line sanity", "Ridge K-line")
          .replace("P14 locked P9 frozen holdout", "P14 frozen");
      }

      function currentWindow() {
        return data.windows[activeWindowIndex];
      }

      function sortRecords(records) {
        const key = activeModel === "finlite" ? "finliteRank" : "kronosRank";
        return [...records].sort((a, b) => a[key] - b[key]);
      }

      function renderMetrics() {
        const win = currentWindow();
        const p21c = data.p21c || {};
        const p25 = data.p25 || {};
        const p26b = data.p26b || {};
        const p22Rows = (data.p22 && data.p22.rows) || [];
        const p25H20 = (p25.rows || []).find((row) => row.horizon === 20);
        const usH20 = p22Rows.find((row) => row.market === "us_etf" && row.horizon === 20);
        const chinaAiH20 = p22Rows.find((row) => row.market === "china_ai_extended" && row.horizon === 20);
        byId("metrics").innerHTML = [
          metric("P25 macro RankIC", fmtScore(p25.macro), `P21c ${fmtScore(p21c.p21cMacro)} / lift ${signedScore((p25.macro || 0) - (p21c.p21cMacro || 0))}`),
          metric("P25 h20 frozen", fmtScore(p25H20 && p25H20.frozenRankIC), `${p25H20 ? p25H20.candidate : "NA"} / pseudo ${fmtScore(p25H20 && p25H20.pseudoRankIC)}`),
          metric("P26b h20 net", fmtPct(p26b.h20LongOnlyNet, 2), "10 bps non-overlap Top-5"),
          metric("P26b LS macro", fmtPct(p26b.longShortMacro && p26b.longShortMacro.macroNet, 2), "frozen 多空实际盘风格"),
          metric("US ETF frozen", fmtScore(usH20 && usH20.rankIC), "外部 ETF 主题池 h20"),
          metric("China AI frozen", fmtScore(chinaAiH20 && chinaAiH20.rankIC), "失败边界：题材漂移后转负")
        ].join("");
      }

      function renderBenchmarkEvidence() {
        const p21c = data.p21c || {};
        const p25 = data.p25 || {};
        const p26b = data.p26b || {};
        const p19 = data.p19 || {};
        const p22Rows = (data.p22 && data.p22.rows) || [];
        const unified = (data.unified && data.unified.cards) || [];
        const p25H20 = (p25.rows || []).find((row) => row.horizon === 20);
        const usH20 = p22Rows.find((row) => row.market === "us_etf" && row.horizon === 20);
        const chinaAiH20 = p22Rows.find((row) => row.market === "china_ai_extended" && row.horizon === 20);
        byId("benchmarkCards").innerHTML = [
          benchmarkCard("Card C 主结果", fmtScore(p25.macro), `P25 在 P21c 专家上做 horizon-specific calibration，较 P21c ${signedScore((p25.macro || 0) - (p21c.p21cMacro || 0))}。`, "good"),
          benchmarkCard("P25 h20 冻结尾段", fmtScore(p25H20 && p25H20.frozenRankIC), `${p25H20 ? p25H20.candidate : "NA"}，pseudo ${fmtScore(p25H20 && p25H20.pseudoRankIC)} / dev ${fmtScore(p25H20 && p25H20.devRankIC)}。`, "good"),
          benchmarkCard("P26b 实际盘风格", fmtPct(p26b.h20LongOnlyNet, 2), `h20 Top-5 10 bps net；h30 因 pseudo 独立窗口不足回退 P21c。`, "good"),
          benchmarkCard("US ETF 外部池", fmtScore(usH20 && usH20.rankIC), "P14 主题选择在美股 ETF 外部池 h20 仍强正，支持主题轮动适用性。", "good"),
          benchmarkCard("China AI 边界", fmtScore(chinaAiH20 && chinaAiH20.rankIC), "AI 扩展股池 frozen h20 转负，说明单一拥挤题材不能直接照搬 ETF 结论。", "bad")
        ].join("");

        byId("p21cHorizonBody").innerHTML = (p21c.rows || []).map((row) => `
          <tr>
            <td>h${row.horizon}</td>
            <td>${row.family}<br><span class="caption">${row.reason}</span></td>
            <td class="${row.meanRankIC >= 0 ? "delta-up" : "delta-down"}">${fmtScore(row.meanRankIC)}</td>
            <td>${fmtPct(row.positiveRate, 1)}</td>
            <td>${fmtPct(row.longShort, 2)}</td>
          </tr>
        `).join("");

        byId("p22FrozenBody").innerHTML = p22Rows.map((row) => `
          <tr>
            <td>${marketLabel(row.market)}</td>
            <td>h${row.horizon}</td>
            <td>${familyLabel(row.family)}</td>
            <td class="${row.rankIC >= 0 ? "delta-up" : "delta-down"}">${fmtScore(row.rankIC)}</td>
            <td>${fmtPct(row.positiveRate, 1)}</td>
            <td>${row.windowCount}</td>
          </tr>
        `).join("");

        byId("p19Cards").innerHTML = (p19.rows || []).map((row) => {
          const tone = row.delta > 0 ? "good" : "bad";
          const body = `P19 best h${row.horizon} RankIC ${fmtScore(row.meanRankIC)}，相对 ${row.baseline} ${signedScore(row.delta)}。`;
          return benchmarkCard(`P19 path h${row.horizon}`, signedScore(row.delta), body, tone);
        }).join("");

        byId("unifiedCards").innerHTML = unified.map((row) => {
          const isLowerBetter = row.metric.includes("scaled_mae");
          const tone = isLowerBetter ? "warn" : toneFor(row.value);
          return benchmarkCard(row.card, fmtScore(row.value), `${row.metric}<br>${row.model}`, tone);
        }).join("");
      }

      function renderRanking() {
        const win = currentWindow();
        const rows = sortRecords(win.records).slice(0, 10);
        byId("rankingTitle").textContent = activeModel === "finlite" ? "FinLite 前十排名" : "Kronos 前十排名";
        byId("rankingCaption").textContent = `${win.label}，资产数 ${win.assetCount}`;
        byId("rankList").innerHTML = rows.map((row) => {
          const rank = activeModel === "finlite" ? row.finliteRank : row.kronosRank;
          const pred = activeModel === "finlite" ? row.finlitePred : row.kronosPred;
          const gapClass = row.rankGap > 0 ? "good" : row.rankGap < 0 ? "bad" : "warn";
          return `
            <button class="rank-row" type="button" data-symbol="${row.symbol}" title="查看 ${row.name}">
              <div class="rank-num">#${rank}</div>
              <div class="asset"><strong>${row.name}</strong><span>${row.symbol} · ${row.theme}</span></div>
              <div class="pill ${pred >= 0 ? "good" : "bad"}">${fmtPct(pred, 2)}</div>
              <div class="pill ${row.trueReturn >= 0 ? "good" : "bad"}">真 ${fmtPct(row.trueReturn, 2)}</div>
              <div class="pill ${gapClass}">${row.rankGap > 0 ? "+" : ""}${row.rankGap}</div>
            </button>`;
        }).join("");
        [...document.querySelectorAll(".rank-row")].forEach((button) => {
          button.addEventListener("click", () => {
            activeSymbol = button.dataset.symbol;
            byId("assetSelect").value = activeSymbol;
            renderAsset();
          });
        });
      }

      function renderDisagreements() {
        const win = currentWindow();
        const rows = [...win.records]
          .sort((a, b) => Math.abs(b.rankGap) - Math.abs(a.rankGap))
          .slice(0, 10);
        const maxGap = Math.max(1, ...rows.map((row) => Math.abs(row.rankGap)));
        byId("disagreementBars").innerHTML = rows.map((row) => {
          const width = Math.max(4, Math.abs(row.rankGap) / maxGap * 50);
          const positive = row.rankGap >= 0;
          return `
            <div class="bar-row" title="${row.name}">
              <div class="bar-label">${row.name}</div>
              <div class="bar-track">
                <div class="bar-fill ${positive ? "" : "negative"}" style="width: ${width}%"></div>
              </div>
              <div class="bar-value ${positive ? "delta-up" : "delta-down"}">${positive ? "+" : ""}${row.rankGap}</div>
          </div>`;
        }).join("");
      }

      function channelLabel(channel) {
        return {
          final: "最终排名",
          raw: "原始排序",
          neutral: "组内排序",
          theme: "主题选择"
        }[channel] || channel;
      }

      function componentLabel(component) {
        return {
          flat: "flat",
          theme: "theme",
          within: "within",
          blend: "blend"
        }[component] || component;
      }

      function rankicText(item) {
        const bits = [];
        if (item.rawRankIC !== undefined && item.rawRankIC !== null) bits.push(`raw ${fmtScore(item.rawRankIC)}`);
        if (item.neutralRankIC !== undefined && item.neutralRankIC !== null) bits.push(`neutral ${fmtScore(item.neutralRankIC)}`);
        if (item.themeRankIC !== undefined && item.themeRankIC !== null) bits.push(`theme ${fmtScore(item.themeRankIC)}`);
        return bits.join(" · ");
      }

      function renderP9() {
        const p9 = data.p9 || {};
        const panel = byId("p9Panel");
        if (!p9.decisions || !p9.decisions.length) {
          panel.style.display = "none";
          return;
        }
        panel.style.display = "";
        byId("p9Caption").textContent = `${p9.market}，${p9.protocol}，h${p9.horizon}，origin ${p9.originDate}`;
        byId("p9Decisions").innerHTML = p9.decisions.map((item) => `
          <div class="decision-row">
            <strong>${channelLabel(item.channel)} · ${componentLabel(item.sourceComponent)}</strong>
            <div class="decision-meta">
              <span>${item.policy}</span>
              <span>${rankicText(item)}</span>
            </div>
            <p>${item.reason}</p>
          </div>
        `).join("");
        byId("p9Note").textContent = "这层把“最终排序”和“诊断解释”分开：final 负责原始资产排名，neutral 检查组内排序是否真实存在，theme 检查是不是只押中了某个板块。";
        const rows = [];
        (p9.finalRows || []).slice(0, 5).forEach((row) => {
          rows.push({ layer: "final", rank: row.rank, name: `${row.name}<br><span class="caption">${row.symbol}</span>`, score: row.score, trueReturn: row.trueReturn });
        });
        (p9.themeRows || []).slice(0, 5).forEach((row) => {
          rows.push({ layer: "theme", rank: row.rank, name: `${row.themeBucket}<br><span class="caption">${row.assetCount} assets</span>`, score: row.score, trueReturn: row.trueReturn });
        });
        (p9.neutralRows || []).slice(0, 5).forEach((row) => {
          rows.push({ layer: "within", rank: row.rank, name: `${row.name}<br><span class="caption">${row.themeBucket}</span>`, score: row.score, trueReturn: row.trueReturn });
        });
        byId("p9LayerBody").innerHTML = rows.map((row) => `
          <tr>
            <td>${row.layer}</td>
            <td>${row.rank}</td>
            <td>${row.name}</td>
            <td>${fmtScore(row.score)}</td>
            <td class="${row.trueReturn >= 0 ? "delta-up" : "delta-down"}">${fmtPct(row.trueReturn, 2)}</td>
          </tr>
        `).join("");
      }

      function renderP10() {
        const p10 = data.p10 || {};
        const panel = byId("p10Panel");
        if (!p10.groups || !p10.groups.length) {
          panel.style.display = "none";
          return;
        }
        panel.style.display = "";
        const positive = p10.groups.filter((row) => row.rankicDrop > 0);
        const maxDrop = Math.max(0.001, ...positive.map((row) => row.rankicDrop));
        byId("p10Importance").innerHTML = p10.groups.slice(0, 12).map((row) => {
          const width = Math.max(2, Math.abs(row.rankicDrop) / maxDrop * 100);
          const modelName = row.model === "p10_flat_final" ? "final" : "within";
          return `
            <div class="importance-row" title="${row.model} · ${row.metric}">
              <div class="bar-label">${modelName} · ${row.group}</div>
              <div class="track"><div class="fill" style="width: ${Math.min(100, width)}%; background: ${row.rankicDrop >= 0 ? "#087f8c" : "#b34351"}"></div></div>
              <div class="bar-value">${fmtScore(row.rankicDrop)}</div>
            </div>
          `;
        }).join("");
        byId("p10ExplanationBody").innerHTML = (p10.explanations || []).map((row) => `
          <tr>
            <td>${row.rank}</td>
            <td>${row.name}<br><span class="caption">${row.symbol}</span></td>
            <td>${row.topGroup}</td>
            <td>${fmtScore(row.topContribution)}</td>
            <td class="${row.trueReturn >= 0 ? "delta-up" : "delta-down"}">${fmtPct(row.trueReturn, 2)}</td>
          </tr>
        `).join("");
      }

      function renderP14() {
        const p14 = data.p14 || {};
        const panel = byId("p14Panel");
        if (!p14.rows || !p14.rows.length) {
          panel.style.display = "none";
          return;
        }
        panel.style.display = "";
        byId("p14Cards").innerHTML = p14.rows.map((row) => `
          <div class="holdout-card">
            <strong>${row.market} · h${row.horizon} · ${row.finalComponent}</strong>
            <div class="caption">${row.frozenOriginStart} → ${row.frozenOriginEnd}，frozen dates ${row.frozenDates}；policy ${row.policy}</div>
            <div class="holdout-metrics">
              <div class="holdout-metric"><span>Dev raw RankIC</span><b>${fmtScore(row.devRawRankIC)}</b></div>
              <div class="holdout-metric"><span>Frozen raw RankIC</span><b>${fmtScore(row.frozenRawRankIC)}</b></div>
              <div class="holdout-metric"><span>Positive rate</span><b>${fmtPct(row.positiveRate, 1)}</b></div>
              <div class="holdout-metric"><span>Neutral RankIC</span><b>${fmtScore(row.frozenNeutralRankIC)}</b></div>
              <div class="holdout-metric"><span>Theme RankIC</span><b>${fmtScore(row.frozenThemeRankIC)}</b></div>
              <div class="holdout-metric"><span>Long-short</span><b>${fmtPct(row.longShortSpread, 2)}</b></div>
            </div>
          </div>
        `).join("");
      }

      function pathFromSpark(values) {
        if (!values.length) return "";
        const w = 600;
        const h = 132;
        const pad = 14;
        return values.map((v, index) => {
          const x = pad + (w - pad * 2) * index / Math.max(1, values.length - 1);
          const y = h - pad - (h - pad * 2) * v;
          return `${index === 0 ? "M" : "L"}${x.toFixed(1)},${y.toFixed(1)}`;
        }).join(" ");
      }

      function renderSpark(row) {
        const path = pathFromSpark(row.spark || []);
        byId("spark").innerHTML = `
          <rect x="0" y="0" width="600" height="132" fill="#fbfcfd"></rect>
          <line x1="0" y1="66" x2="600" y2="66" stroke="#d8e0e8"></line>
          <path d="${path}" fill="none" stroke="#1f5e99" stroke-width="4" vector-effect="non-scaling-stroke"></path>
        `;
      }

      function featureCell(label, value, formatter = (x) => x) {
        const shown = value === null || value === undefined ? "NA" : formatter(value);
        return `<div class="feature"><span>${label}</span><strong>${shown}</strong></div>`;
      }

      function renderAsset() {
        const win = currentWindow();
        if (!activeSymbol || !win.records.some((row) => row.symbol === activeSymbol)) {
          activeSymbol = sortRecords(win.records)[0].symbol;
        }
        const row = win.records.find((item) => item.symbol === activeSymbol);
        byId("assetTitle").textContent = `${row.name} · K线解释`;
        byId("assetCaption").textContent = `${row.symbol}，FinLite #${row.finliteRank} / Kronos #${row.kronosRank} / 真实 #${row.trueRank}；${row.summary}`;
        renderSpark(row);
        byId("tagList").innerHTML = row.tags.map((tag) => `<span class="tag">${tag}</span>`).join("");
        const f = row.features;
        byId("featureGrid").innerHTML = [
          featureCell("收盘位置", f.closeLocation, (x) => fmtPct(x, 1)),
          featureCell("实体占比", f.bodyRatio, (x) => fmtPct(x, 1)),
          featureCell("上影线", f.upperShadow, (x) => fmtPct(x, 1)),
          featureCell("下影线", f.lowerShadow, (x) => fmtPct(x, 1)),
          featureCell("5日收益", f.ret5, (x) => fmtPct(x, 2)),
          featureCell("20日收益", f.ret20, (x) => fmtPct(x, 2)),
          featureCell("20日波动", f.vol20, (x) => fmtPct(x, 2)),
          featureCell("量能 z-score", f.volumeZ, (x) => Number(x).toFixed(2))
        ].join("");
      }

      function renderComparison() {
        const win = currentWindow();
        const rows = [...win.records].sort((a, b) => a.finliteRank - b.finliteRank);
        byId("comparisonBody").innerHTML = rows.map((row) => `
          <tr>
            <td>${row.name}<br><span class="caption">${row.symbol}</span></td>
            <td>${row.finliteRank}</td>
            <td>${row.kronosRank}</td>
            <td>${row.trueRank}</td>
            <td>${fmtPct(row.finlitePred, 2)}</td>
            <td>${fmtPct(row.kronosPred, 2)}</td>
            <td class="${row.trueReturn >= 0 ? "delta-up" : "delta-down"}">${fmtPct(row.trueReturn, 2)}</td>
            <td class="${row.rankGap >= 0 ? "delta-up" : "delta-down"}">${row.rankGap > 0 ? "+" : ""}${row.rankGap}</td>
          </tr>
        `).join("");
      }

      function populateControls() {
        const windowSelect = byId("windowSelect");
        windowSelect.innerHTML = data.windows.map((win, index) => `<option value="${index}">${win.label}</option>`).join("");
        windowSelect.value = String(activeWindowIndex);
        windowSelect.addEventListener("change", () => {
          activeWindowIndex = Number(windowSelect.value);
          activeSymbol = null;
          populateAssetSelect();
          renderAll();
        });
        byId("finliteView").addEventListener("click", () => {
          activeModel = "finlite";
          byId("finliteView").classList.add("active");
          byId("kronosView").classList.remove("active");
          renderRanking();
        });
        byId("kronosView").addEventListener("click", () => {
          activeModel = "kronos";
          byId("kronosView").classList.add("active");
          byId("finliteView").classList.remove("active");
          renderRanking();
        });
        byId("assetSelect").addEventListener("change", () => {
          activeSymbol = byId("assetSelect").value;
          renderAsset();
        });
      }

      function populateAssetSelect() {
        const win = currentWindow();
        const rows = sortRecords(win.records);
        byId("assetSelect").innerHTML = rows.map((row) => `<option value="${row.symbol}">${row.name} · ${row.symbol}</option>`).join("");
        activeSymbol = activeSymbol || rows[0].symbol;
        byId("assetSelect").value = activeSymbol;
      }

      function renderAll() {
        const win = currentWindow();
        byId("stamp").innerHTML = `生成时间 ${data.generatedAt}<br>窗口 ${win.targetStart} 到 ${win.targetEnd}`;
        renderMetrics();
        renderBenchmarkEvidence();
        renderP9();
        renderP10();
        renderP14();
        renderRanking();
        renderDisagreements();
        renderAsset();
        renderComparison();
      }

      populateControls();
      populateAssetSelect();
      renderAll();
    </script>
  </body>
</html>
"""


def main() -> None:
    data = build_demo_data()
    html = HTML_TEMPLATE.replace("__DEMO_DATA__", json.dumps(data, ensure_ascii=False, separators=(",", ":")))
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(html, encoding="utf-8")
    print(f"Saved P4 teacher demo: {OUTPUT_PATH}")
    print(f"windows={len(data['windows'])}, latest_assets={data['summary']['assetCountLatest']}")


if __name__ == "__main__":
    main()
