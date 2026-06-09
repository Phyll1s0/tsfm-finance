#!/usr/bin/env python3
"""Audit P60 long-short legs and try a dev-locked short-confidence guard."""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metrics-dir", type=Path, default=Path("results/metrics"))
    parser.add_argument("--input-prefix", default="p60_qlib_style_investment_simulation")
    parser.add_argument("--output-prefix", default="p60_short_leg_calibration_audit")
    parser.add_argument("--cost-bps", type=float, default=10.0)
    parser.add_argument("--mode", default="nonoverlap")
    parser.add_argument("--top-strategy", default="top20")
    parser.add_argument("--long-short-strategy", default="long_short_top_bottom20")
    return parser.parse_args()


def markdown_table(frame: pd.DataFrame, columns: list[str], max_rows: int | None = None) -> str:
    if frame.empty:
        return "(empty)"
    data = frame.loc[:, [col for col in columns if col in frame.columns]].copy()
    if max_rows is not None:
        data = data.head(max_rows)
    headers = list(data.columns)
    lines = [
        "|" + "|".join(headers) + "|",
        "|" + "|".join(["---"] * len(headers)) + "|",
    ]
    for _, row in data.iterrows():
        vals: list[str] = []
        for col in headers:
            value = row[col]
            if pd.isna(value):
                vals.append("")
            elif isinstance(value, (float, np.floating)):
                vals.append(f"{float(value):.6g}")
            else:
                vals.append(str(value))
        lines.append("|" + "|".join(vals) + "|")
    return "\n".join(lines)


def max_drawdown(returns: pd.Series) -> float:
    if returns.empty:
        return float("nan")
    curve = returns.fillna(0.0).cumsum()
    drawdown = curve - curve.cummax()
    return float(drawdown.min())


def summarize_events(frame: pd.DataFrame, return_col: str = "net_holding_return") -> pd.Series:
    if frame.empty:
        return pd.Series(dtype=float)
    horizon = float(frame["horizon"].iloc[0])
    daily = frame[return_col].astype(float) / horizon
    aer = float(daily.mean() * 252.0)
    vol = float(daily.std(ddof=1) * math.sqrt(252.0)) if len(daily) > 1 else float("nan")
    ir = aer / vol if vol and not math.isnan(vol) else float("nan")
    return pd.Series(
        {
            "window_count": int(len(frame)),
            "mean_turnover": float(frame.get("turnover", pd.Series(np.nan, index=frame.index)).mean()),
            "mean_net_holding_return": float(frame[return_col].mean()),
            "AER_annualized_excess_return": aer,
            "annualized_volatility": vol,
            "IR_information_ratio": ir,
            "max_drawdown": max_drawdown(frame[return_col].astype(float)),
            "positive_period_rate": float((frame[return_col].astype(float) > 0).mean()),
        }
    )


def load_inputs(metrics_dir: Path, prefix: str, mode: str, cost_bps: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    costs = pd.read_csv(metrics_dir / f"{prefix}_event_costs.csv", parse_dates=["origin_date", "target_end"])
    holdings = pd.read_csv(metrics_dir / f"{prefix}_holdings.csv", parse_dates=["origin_date", "target_end"])
    costs["cost_bps"] = costs["cost_bps"].astype(float)
    costs = costs[costs["mode"].astype(str).eq(mode) & costs["cost_bps"].eq(float(cost_bps))].copy()
    return costs, holdings


def build_leg_summary(events: pd.DataFrame, long_short_strategy: str) -> pd.DataFrame:
    ls = events[events["strategy"].astype(str).eq(long_short_strategy)].copy()
    ls["long_raw_avg_return"] = ls["long_leg_return"].astype(float) / 0.5
    ls["bottom_raw_avg_return"] = -ls["short_leg_return"].astype(float) / 0.5
    ls["long_leg_positive"] = ls["long_leg_return"].astype(float) > 0
    ls["short_leg_positive"] = ls["short_leg_return"].astype(float) > 0
    ls["both_legs_positive"] = ls["long_leg_positive"] & ls["short_leg_positive"]
    ls["both_legs_negative"] = (~ls["long_leg_positive"]) & (~ls["short_leg_positive"])
    rows: list[pd.Series] = []
    for (period, horizon), group in ls.groupby(["period", "horizon"], sort=True):
        row = summarize_events(group)
        row["period_scope"] = period
        row["horizon"] = int(horizon)
        row["mean_long_leg_return"] = float(group["long_leg_return"].mean())
        row["mean_short_leg_return"] = float(group["short_leg_return"].mean())
        row["mean_long_raw_avg_return"] = float(group["long_raw_avg_return"].mean())
        row["mean_bottom_raw_avg_return"] = float(group["bottom_raw_avg_return"].mean())
        row["long_leg_positive_rate"] = float(group["long_leg_positive"].mean())
        row["short_leg_positive_rate"] = float(group["short_leg_positive"].mean())
        row["both_legs_positive_rate"] = float(group["both_legs_positive"].mean())
        row["both_legs_negative_rate"] = float(group["both_legs_negative"].mean())
        bad = group[group["net_holding_return"].astype(float) <= 0]
        row["bad_window_count"] = int(len(bad))
        row["bad_long_leg_negative_rate"] = float((bad["long_leg_return"].astype(float) <= 0).mean()) if len(bad) else float("nan")
        row["bad_short_leg_negative_rate"] = float((bad["short_leg_return"].astype(float) <= 0).mean()) if len(bad) else float("nan")
        rows.append(row)
    return pd.DataFrame(rows)


def add_side_rank(holdings: pd.DataFrame) -> pd.DataFrame:
    frame = holdings.copy()
    frame["rank"] = pd.to_numeric(frame["rank"], errors="coerce")
    frame["score"] = pd.to_numeric(frame["score"], errors="coerce")
    pieces = []
    keys = ["model_label", "horizon", "strategy", "origin_date", "side"]
    for _, group in frame.groupby(keys, sort=False):
        side = str(group["side"].iloc[0])
        if side == "short":
            ordered = group.sort_values("score", ascending=True).copy()
        else:
            ordered = group.sort_values("score", ascending=False).copy()
        ordered["side_rank"] = np.arange(1, len(ordered) + 1)
        pieces.append(ordered)
    return pd.concat(pieces, ignore_index=True) if pieces else frame


def build_rank_bucket_summary(events: pd.DataFrame, holdings: pd.DataFrame, long_short_strategy: str) -> pd.DataFrame:
    ls_keys = events[events["strategy"].astype(str).eq(long_short_strategy)][
        ["model_label", "horizon", "strategy", "origin_date", "target_end"]
    ].drop_duplicates()
    selected = holdings.merge(ls_keys, on=["model_label", "horizon", "strategy", "origin_date", "target_end"], how="inner")
    selected = add_side_rank(selected)
    selected["rank_bucket"] = pd.cut(
        selected["side_rank"],
        bins=[0, 5, 10, 15, 20, 10_000],
        labels=["01-05", "06-10", "11-15", "16-20", "21+"],
        right=True,
    )
    selected["side_alpha_return"] = np.where(
        selected["side"].astype(str).eq("short"),
        -selected["true_return"].astype(float),
        selected["true_return"].astype(float),
    )
    grouped = selected.groupby(["period", "horizon", "side", "rank_bucket"], observed=True, sort=True)
    return grouped.agg(
        sample_count=("true_return", "size"),
        mean_true_return=("true_return", "mean"),
        mean_side_alpha_return=("side_alpha_return", "mean"),
        mean_score=("score", "mean"),
    ).reset_index().rename(columns={"period": "period_scope"})


def build_event_features(events: pd.DataFrame, holdings: pd.DataFrame, long_short_strategy: str, top_strategy: str) -> pd.DataFrame:
    keys = ["model_label", "horizon", "origin_date", "target_end", "period"]
    ls_events = events[events["strategy"].astype(str).eq(long_short_strategy)].copy()
    top_events = events[events["strategy"].astype(str).eq(top_strategy)].copy()
    top_cols = keys + ["net_holding_return", "turnover"]
    merged = ls_events.merge(
        top_events[top_cols].rename(columns={"net_holding_return": "top_net_holding_return", "turnover": "top_turnover"}),
        on=keys,
        how="left",
    )

    ls_keys = ls_events[["model_label", "horizon", "strategy", "origin_date", "target_end"]].drop_duplicates()
    selected = holdings.merge(ls_keys, on=["model_label", "horizon", "strategy", "origin_date", "target_end"], how="inner")
    side_stats = selected.groupby(["model_label", "horizon", "origin_date", "target_end", "side"]).agg(
        score_mean=("score", "mean"),
        score_min=("score", "min"),
        score_max=("score", "max"),
        score_std=("score", "std"),
        true_return_mean=("true_return", "mean"),
    ).reset_index()
    wide = side_stats.pivot_table(
        index=["model_label", "horizon", "origin_date", "target_end"],
        columns="side",
        values=["score_mean", "score_min", "score_max", "score_std", "true_return_mean"],
        aggfunc="first",
    )
    wide.columns = [f"{metric}_{side}" for metric, side in wide.columns]
    wide = wide.reset_index()
    merged = merged.merge(wide, on=["model_label", "horizon", "origin_date", "target_end"], how="left")
    merged["score_gap_mean"] = merged["score_mean_long"] - merged["score_mean_short"]
    merged["score_tail_margin"] = merged["score_min_long"] - merged["score_max_short"]
    merged["short_success"] = merged["short_leg_return"].astype(float) > 0
    merged["long_success"] = merged["long_leg_return"].astype(float) > 0
    return merged


def evaluate_short_confidence_guard(features: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    candidates = []
    eval_rows = []
    for horizon, group in features.groupby("horizon", sort=True):
        dev = group[group["period"].astype(str).eq("dev_test")].copy()
        if dev.empty:
            continue
        quantiles = [0.0, 0.25, 0.5, 0.75, 0.9]
        thresholds = sorted(set(float(dev["score_gap_mean"].quantile(q)) for q in quantiles if dev["score_gap_mean"].notna().any()))
        best = None
        for threshold in thresholds:
            tmp = dev.copy()
            tmp["use_long_short"] = tmp["score_gap_mean"].astype(float) >= threshold
            tmp["hybrid_net_holding_return"] = np.where(
                tmp["use_long_short"],
                tmp["net_holding_return"].astype(float),
                tmp["top_net_holding_return"].astype(float),
            )
            tmp["hybrid_turnover"] = np.where(tmp["use_long_short"], tmp["turnover"].astype(float), tmp["top_turnover"].astype(float))
            eval_frame = tmp.copy()
            eval_frame["turnover"] = eval_frame["hybrid_turnover"]
            row = summarize_events(eval_frame, "hybrid_net_holding_return")
            row["horizon"] = int(horizon)
            row["threshold"] = threshold
            row["dev_use_long_short_rate"] = float(tmp["use_long_short"].mean())
            if best is None or row["mean_net_holding_return"] > best["mean_net_holding_return"]:
                best = row
        if best is None:
            continue
        candidates.append(best)
        threshold = float(best["threshold"])
        for period, period_group in group.groupby("period", sort=True):
            tmp = period_group.copy()
            tmp["use_long_short"] = tmp["score_gap_mean"].astype(float) >= threshold
            tmp["hybrid_net_holding_return"] = np.where(
                tmp["use_long_short"],
                tmp["net_holding_return"].astype(float),
                tmp["top_net_holding_return"].astype(float),
            )
            tmp["hybrid_turnover"] = np.where(tmp["use_long_short"], tmp["turnover"].astype(float), tmp["top_turnover"].astype(float))
            eval_frame = tmp.copy()
            eval_frame["turnover"] = eval_frame["hybrid_turnover"]
            row = summarize_events(eval_frame, "hybrid_net_holding_return")
            row["period_scope"] = period
            row["horizon"] = int(horizon)
            row["threshold"] = threshold
            row["use_long_short_rate"] = float(tmp["use_long_short"].mean())
            row["baseline_longshort_mean_net"] = float(tmp["net_holding_return"].mean())
            row["fallback_top20_mean_net"] = float(tmp["top_net_holding_return"].mean())
            row["hybrid_minus_longshort_mean_net"] = row["mean_net_holding_return"] - row["baseline_longshort_mean_net"]
            row["hybrid_minus_top20_mean_net"] = row["mean_net_holding_return"] - row["fallback_top20_mean_net"]
            eval_rows.append(row)
    return pd.DataFrame(candidates), pd.DataFrame(eval_rows)


def write_report(path: Path, leg: pd.DataFrame, buckets: pd.DataFrame, candidates: pd.DataFrame, guard: pd.DataFrame) -> None:
    leg_cols = [
        "period_scope",
        "horizon",
        "window_count",
        "mean_net_holding_return",
        "mean_long_leg_return",
        "mean_short_leg_return",
        "long_leg_positive_rate",
        "short_leg_positive_rate",
        "bad_window_count",
        "bad_long_leg_negative_rate",
        "bad_short_leg_negative_rate",
    ]
    bucket_cols = ["period_scope", "horizon", "side", "rank_bucket", "sample_count", "mean_true_return", "mean_side_alpha_return", "mean_score"]
    candidate_cols = ["horizon", "threshold", "mean_net_holding_return", "AER_annualized_excess_return", "dev_use_long_short_rate"]
    guard_cols = [
        "period_scope",
        "horizon",
        "threshold",
        "use_long_short_rate",
        "mean_net_holding_return",
        "AER_annualized_excess_return",
        "IR_information_ratio",
        "max_drawdown",
        "baseline_longshort_mean_net",
        "fallback_top20_mean_net",
        "hybrid_minus_longshort_mean_net",
        "hybrid_minus_top20_mean_net",
    ]
    lines = [
        "# P60.6 Short-leg Calibration Audit",
        "",
        "This audit decomposes P60.5 long-short returns into long and short legs, then tests a simple dev-locked short-confidence guard.",
        "",
        "## Long / Short Leg Summary",
        "",
        markdown_table(leg.sort_values(["period_scope", "horizon"]), leg_cols),
        "",
        "## Rank Bucket Diagnostics",
        "",
        markdown_table(buckets.sort_values(["period_scope", "horizon", "side", "rank_bucket"]), bucket_cols, max_rows=80),
        "",
        "## Dev-selected Score-gap Thresholds",
        "",
        markdown_table(candidates.sort_values(["horizon"]), candidate_cols),
        "",
        "## Hybrid Guard Evaluation",
        "",
        markdown_table(guard.sort_values(["period_scope", "horizon"]), guard_cols),
        "",
        "## Interpretation",
        "",
        "- `short_leg_return > 0` means the bottom basket fell and the short leg helped.",
        "- The score-gap guard is deliberately simple: choose a threshold on dev_test only, use long-short when the top-bottom score gap is high, otherwise fall back to top20.",
        "- If this post-hoc guard does not improve frozen results, P60.6 should move to training-time asymmetric loss or bottom-basket calibration.",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def write_csv(frame: pd.DataFrame, path: Path, sort_cols: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    cols = [col for col in sort_cols if col in frame.columns]
    out = frame.sort_values(cols).reset_index(drop=True) if cols else frame.copy()
    out.to_csv(path, index=False, float_format="%.12g")


def main() -> None:
    args = parse_args()
    events, holdings = load_inputs(args.metrics_dir, args.input_prefix, args.mode, args.cost_bps)
    leg = build_leg_summary(events, args.long_short_strategy)
    buckets = build_rank_bucket_summary(events, holdings, args.long_short_strategy)
    features = build_event_features(events, holdings, args.long_short_strategy, args.top_strategy)
    candidates, guard = evaluate_short_confidence_guard(features)

    prefix = args.output_prefix
    write_csv(leg, args.metrics_dir / f"{prefix}_leg_summary.csv", ["period_scope", "horizon"])
    write_csv(buckets, args.metrics_dir / f"{prefix}_rank_bucket_summary.csv", ["period_scope", "horizon", "side", "rank_bucket"])
    write_csv(features, args.metrics_dir / f"{prefix}_event_features.csv", ["period", "horizon", "origin_date"])
    write_csv(candidates, args.metrics_dir / f"{prefix}_dev_thresholds.csv", ["horizon"])
    write_csv(guard, args.metrics_dir / f"{prefix}_guard_summary.csv", ["period_scope", "horizon"])
    report = args.metrics_dir / f"{prefix}_report.md"
    write_report(report, leg, buckets, candidates, guard)
    print(f"wrote {report}")
    if not guard.empty:
        print(guard.sort_values(["period_scope", "horizon"]).to_string(index=False))


if __name__ == "__main__":
    main()
