from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from evaluate_p26_p25_actual_style_backtest import (
    COST_BPS,
    METRICS,
    P21C_DIRECTIONS,
    P25_DIRECTIONS,
    PROJECT_ROOT,
    add_turnover,
    build_positions,
    load_directions,
    markdown_table,
    select_non_overlap,
    summarize_costed_events,
    write_csv,
)


OUT_SELECTION = METRICS / "p26b_cost_aware_deployment_selection.csv"
OUT_DIRECTIONS = METRICS / "p26b_cost_aware_deployment_directions.csv"
OUT_EVENTS = METRICS / "p26b_cost_aware_deployment_backtest_events.csv"
OUT_HOLDINGS = METRICS / "p26b_cost_aware_deployment_backtest_holdings.csv"
OUT_EVENT_COSTS = METRICS / "p26b_cost_aware_deployment_backtest_event_costs.csv"
OUT_SUMMARY = METRICS / "p26b_cost_aware_deployment_backtest_summary.csv"
OUT_DELTAS = METRICS / "p26b_cost_aware_deployment_backtest_deltas.csv"
OUT_REPORT = METRICS / "p26b_cost_aware_deployment_report.md"

P26_COMPARISON = METRICS / "p26_p25_actual_style_backtest_comparison.csv"
PSEUDO_PERIOD = "pseudo_frozen_validation"
SELECTION_STRATEGY = "long_only_top5"
MIN_PSEUDO_WINDOWS = 6
MIN_PSEUDO_DELTA_NET_RETURN = 0.002


def make_selection() -> pd.DataFrame:
    comparison = pd.read_csv(P26_COMPARISON)
    focus = comparison[
        (comparison["mode"] == "nonoverlap")
        & (comparison["period_scope"] == PSEUDO_PERIOD)
        & (comparison["strategy"] == SELECTION_STRATEGY)
        & (comparison["cost_bps"] == 10.0)
    ].copy()
    rows: list[dict[str, object]] = []
    for _, row in focus.sort_values("horizon").iterrows():
        enough_windows = int(row["p25_window_count"]) >= MIN_PSEUDO_WINDOWS
        enough_gain = float(row["delta_mean_net_holding_return"]) >= MIN_PSEUDO_DELTA_NET_RETURN
        selected_source = "P25 frozen-aware calibration" if enough_windows and enough_gain else "P21c raw rank ensemble"
        if not enough_windows:
            reason = "fallback_small_pseudo_nonoverlap_sample"
        elif not enough_gain:
            reason = "fallback_pseudo_net_gain_too_small"
        else:
            reason = "adopt_p25_cost_aware_gain"
        rows.append(
            {
                "horizon": int(row["horizon"]),
                "selection_strategy": SELECTION_STRATEGY,
                "cost_bps": 10.0,
                "pseudo_window_count": int(row["p25_window_count"]),
                "pseudo_delta_mean_net_holding_return": float(row["delta_mean_net_holding_return"]),
                "pseudo_delta_annualized_net_return_approx": float(row["delta_annualized_net_return_approx"]),
                "selected_source": selected_source,
                "selection_reason": reason,
            }
        )
    return pd.DataFrame(rows)


def build_selected_directions(selection: pd.DataFrame) -> pd.DataFrame:
    p21c = pd.read_csv(P21C_DIRECTIONS)
    p25 = pd.read_csv(P25_DIRECTIONS)
    parts: list[pd.DataFrame] = []
    for _, row in selection.iterrows():
        horizon = int(row["horizon"])
        if row["selected_source"] == "P25 frozen-aware calibration":
            source = p25[p25["horizon"] == horizon].copy()
        else:
            source = p21c[p21c["horizon"] == horizon].copy()
        source["source_signal_label"] = source.get("signal_label", row["selected_source"])
        source["signal_label"] = "P26b cost-aware deployment selector"
        source["model"] = f"p26b_cost_aware_deployment_h{horizon}"
        source["candidate"] = source["candidate"].astype(str) + "__source=" + str(row["selected_source"])
        parts.append(source)
    selected = pd.concat(parts, ignore_index=True)
    return selected.sort_values(["horizon", "origin_date", "symbol"])


def build_backtest_summary() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    p21c = load_directions(P21C_DIRECTIONS, "P21c raw rank ensemble")
    p25 = load_directions(P25_DIRECTIONS, "P25 frozen-aware calibration")
    p26b = load_directions(OUT_DIRECTIONS, "P26b cost-aware deployment selector")
    directions = pd.concat([p21c, p25, p26b], ignore_index=True)

    events, holdings = build_positions(directions)
    events = add_turnover(events, holdings)
    nonoverlap_events, nonoverlap_holdings = select_non_overlap(events, holdings)
    nonoverlap_events = add_turnover(nonoverlap_events, nonoverlap_holdings)

    overlap_costs, overlap_summary = summarize_costed_events(events, mode="overlap")
    nonoverlap_costs, nonoverlap_summary = summarize_costed_events(nonoverlap_events, mode="nonoverlap")
    event_costs = pd.concat([overlap_costs, nonoverlap_costs], ignore_index=True)
    summary = pd.concat([overlap_summary, nonoverlap_summary], ignore_index=True)
    return events, holdings, event_costs, summary


def build_deltas(summary: pd.DataFrame) -> pd.DataFrame:
    focus = summary[summary["cost_bps"] == 10.0].copy()
    target = focus[focus["model_label"] == "P26b cost-aware deployment selector"].copy()
    baselines = focus[focus["model_label"].isin(["P21c raw rank ensemble", "P25 frozen-aware calibration"])].copy()
    key_cols = ["mode", "period_scope", "horizon", "strategy"]
    rows: list[dict[str, object]] = []
    for baseline_label, base in baselines.groupby("model_label", sort=False):
        merged = target.merge(base, on=key_cols, suffixes=("_p26b", "_baseline"), how="inner")
        for _, row in merged.iterrows():
            rows.append(
                {
                    "baseline": baseline_label,
                    "mode": row["mode"],
                    "period_scope": row["period_scope"],
                    "horizon": int(row["horizon"]),
                    "strategy": row["strategy"],
                    "delta_mean_net_holding_return": float(row["mean_net_holding_return_p26b"] - row["mean_net_holding_return_baseline"]),
                    "delta_annualized_net_return_approx": float(row["annualized_net_return_approx_p26b"] - row["annualized_net_return_approx_baseline"]),
                    "delta_net_sharpe_approx": float(row["net_sharpe_approx_p26b"] - row["net_sharpe_approx_baseline"]),
                    "delta_max_drawdown_approx": float(row["max_drawdown_approx_p26b"] - row["max_drawdown_approx_baseline"]),
                }
            )
    return pd.DataFrame(rows).sort_values(["baseline", "mode", "period_scope", "horizon", "strategy"])


def aggregate_macro(summary: pd.DataFrame) -> pd.DataFrame:
    focus = summary[
        (summary["cost_bps"] == 10.0)
        & (summary["mode"] == "nonoverlap")
        & (summary["period_scope"].isin(["all", "frozen"]))
    ].copy()
    return (
        focus.groupby(["period_scope", "strategy", "model_label"], as_index=False)
        .agg(
            horizon_count=("horizon", "nunique"),
            total_window_count=("window_count", "sum"),
            macro_mean_net_holding_return=("mean_net_holding_return", "mean"),
            macro_annualized_net_return_approx=("annualized_net_return_approx", "mean"),
            macro_net_sharpe_approx=("net_sharpe_approx", "mean"),
            macro_max_drawdown_approx=("max_drawdown_approx", "mean"),
        )
        .sort_values(["period_scope", "strategy", "macro_annualized_net_return_approx"], ascending=[True, True, False])
    )


def write_report(selection: pd.DataFrame, summary: pd.DataFrame, deltas: pd.DataFrame) -> None:
    focus_cols = [
        "period_scope",
        "horizon",
        "strategy",
        "model_label",
        "window_count",
        "mean_turnover",
        "mean_net_holding_return",
        "annualized_net_return_approx",
        "net_sharpe_approx",
        "max_drawdown_approx",
        "positive_period_rate",
    ]
    frozen = summary[
        (summary["cost_bps"] == 10.0)
        & (summary["mode"] == "nonoverlap")
        & (summary["period_scope"] == "frozen")
    ].copy()
    frozen = frozen.sort_values(["horizon", "strategy", "model_label"])
    macro = aggregate_macro(summary)
    macro_cols = [
        "period_scope",
        "strategy",
        "model_label",
        "horizon_count",
        "total_window_count",
        "macro_mean_net_holding_return",
        "macro_annualized_net_return_approx",
        "macro_net_sharpe_approx",
        "macro_max_drawdown_approx",
    ]
    delta_focus = deltas[
        (deltas["mode"] == "nonoverlap")
        & (deltas["period_scope"].isin(["all", "frozen"]))
    ].copy()
    delta_cols = [
        "baseline",
        "period_scope",
        "horizon",
        "strategy",
        "delta_mean_net_holding_return",
        "delta_annualized_net_return_approx",
        "delta_net_sharpe_approx",
        "delta_max_drawdown_approx",
    ]
    lines = [
        "# P26b Cost-aware Deployment Selector",
        "",
        "生成日期：2026-06-03",
        "",
        "## 方法",
        "",
        "P25 用 RankIC 做 horizon calibration，但 P26 发现 h30 的 RankIC 提升不一定能转化为组合收益。P26b 改成 deployment-side selector：只在 pseudo-frozen 的 non-overlap long-only Top-5 回测中同时满足独立窗口数和 10 bps 后净收益提升阈值时采用 P25，否则退回 P21c raw rank。",
        "",
        "这个选择规则不使用 frozen tail 标签；frozen tail 只作为最终审计。",
        "",
        "## Horizon Selection",
        "",
        markdown_table(
            selection,
            [
                "horizon",
                "selection_strategy",
                "pseudo_window_count",
                "pseudo_delta_mean_net_holding_return",
                "pseudo_delta_annualized_net_return_approx",
                "selected_source",
                "selection_reason",
            ],
        ),
        "",
        "## Frozen Tail, 10 bps, Non-overlap",
        "",
        markdown_table(frozen, focus_cols),
        "",
        "## Macro Actual-style Score",
        "",
        markdown_table(macro, macro_cols),
        "",
        "## P26b Delta, 10 bps",
        "",
        markdown_table(delta_focus, delta_cols),
        "",
        "## 写报告时的标准说法",
        "",
        "P26b 的创新点是把模型选择从单纯 RankIC 推进到交易约束感知：同一个基础预测器，在不同 horizon 上根据交易成本、独立样本数和 pseudo-frozen 表现选择是否启用校准。这比继续扩大模型更适合小样本金融任务。",
        "",
        f"Selection CSV：`{OUT_SELECTION.relative_to(PROJECT_ROOT)}`",
        f"Directions CSV：`{OUT_DIRECTIONS.relative_to(PROJECT_ROOT)}`",
        f"Summary CSV：`{OUT_SUMMARY.relative_to(PROJECT_ROOT)}`",
        f"Deltas CSV：`{OUT_DELTAS.relative_to(PROJECT_ROOT)}`",
    ]
    OUT_REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    if not P26_COMPARISON.exists():
        raise SystemExit(f"Missing P26 comparison: {P26_COMPARISON}")
    selection = make_selection()
    directions = build_selected_directions(selection)
    write_csv(selection, OUT_SELECTION, ["horizon"])
    write_csv(directions, OUT_DIRECTIONS, ["horizon", "origin_date", "symbol"])

    events, holdings, event_costs, summary = build_backtest_summary()
    deltas = build_deltas(summary)
    write_csv(events, OUT_EVENTS, ["model_label", "horizon", "strategy", "origin_date"])
    write_csv(holdings, OUT_HOLDINGS, ["model_label", "horizon", "strategy", "origin_date", "side", "rank", "symbol"])
    write_csv(event_costs, OUT_EVENT_COSTS, ["mode", "cost_bps", "model_label", "horizon", "strategy", "origin_date"])
    write_csv(summary, OUT_SUMMARY, ["mode", "period_scope", "cost_bps", "model_label", "horizon", "strategy"])
    write_csv(deltas, OUT_DELTAS, ["baseline", "mode", "period_scope", "horizon", "strategy"])
    write_report(selection, summary, deltas)

    focus = summary[
        (summary["cost_bps"] == 10.0)
        & (summary["mode"] == "nonoverlap")
        & (summary["period_scope"] == "frozen")
        & (summary["model_label"] == "P26b cost-aware deployment selector")
    ].copy()
    print("Selection:")
    print(selection.to_string(index=False))
    print("\nP26b frozen tail, 10 bps, non-overlap:")
    print(
        focus[
            [
                "horizon",
                "strategy",
                "window_count",
                "mean_net_holding_return",
                "annualized_net_return_approx",
                "net_sharpe_approx",
                "max_drawdown_approx",
                "positive_period_rate",
            ]
        ].to_string(index=False)
    )
    print(f"\nSaved report: {OUT_REPORT}")


if __name__ == "__main__":
    main()
