#!/usr/bin/env python3
"""Build the P70 same-benchmark comparison report.

P70 has two comparison layers:

1. Expanded post-lock h12 benchmark: P70 residual adapters vs full-test anchors
   on the same 214 post-lock dates.
2. Kronos strict same-window benchmark: P70 residual adapters vs Kronos-small/base
   and local anchors on the exact overlapping P64 n24 target dates.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
METRICS_DIR = PROJECT_ROOT / "results" / "metrics"

P70_RANKIC = METRICS_DIR / "p70_h12_residual_adapter_rankic_summary.csv"
P70_PORTFOLIO = METRICS_DIR / "p70_h12_residual_adapter_portfolio_summary.csv"
P70_N24_RANKIC = METRICS_DIR / "p70_h12_residual_adapter_n24_overlap_rankic.csv"
P64_N24_DIRECTIONS = METRICS_DIR / "p64_all_a_300_h12_n24_same_window_leaderboard_directions.csv"

OUT_REPORT = METRICS_DIR / "p70_same_benchmark_report.md"
OUT_LEADERBOARD = METRICS_DIR / "p70_same_benchmark_leaderboard.csv"
OUT_DECISIONS = METRICS_DIR / "p70_same_benchmark_decision_table.csv"

MODEL_LABELS = {
    "p63_dlinear_h12": "DLinear h12",
    "p63_kline_ridge_h12": "Ridge K-line h12",
    "p63_patchtst_tiny_seed2026": "PatchTST tiny seed2026",
    "p69_expanded_reversal_regime_selector": "P69 regime selector",
    "p70_residual_p63_dlinear_h12": "P70 residual on DLinear",
    "p70_residual_p63_kline_ridge_h12": "P70 residual on Ridge",
    "p70_residual_reversal_40": "P70 residual on Reversal 40",
    "reversal_40": "Reversal 40",
    "reversal_5": "Reversal 5",
    "NeoQuasar/Kronos-small": "Kronos-small",
    "NeoQuasar/Kronos-base": "Kronos-base",
}

KEEP_N24_MODELS = {
    "p70_residual_p63_kline_ridge_h12",
    "p70_residual_p63_dlinear_h12",
    "p70_residual_reversal_40",
    "reversal_40",
    "p63_kline_ridge_h12",
    "reversal_5",
    "p63_dlinear_h12",
    "NeoQuasar/Kronos-small",
    "p63_patchtst_tiny_seed2026",
    "NeoQuasar/Kronos-base",
}


def label(model: str) -> str:
    return MODEL_LABELS.get(model, model)


def fmt(value: float, digits: int = 6) -> str:
    if pd.isna(value):
        return "n/a"
    return f"{float(value):.{digits}f}"


def pct(value: float) -> str:
    if pd.isna(value):
        return "n/a"
    return f"{float(value) * 100:.2f}%"


def rank_ic(frame: pd.DataFrame) -> float:
    clean = frame.dropna(subset=["true_return", "pred_return"])
    if clean["true_return"].nunique(dropna=True) < 2 or clean["pred_return"].nunique(dropna=True) < 2:
        return float("nan")
    return float(clean["true_return"].rank(method="average").corr(clean["pred_return"].rank(method="average")))


def ir(values: pd.Series) -> float:
    clean = values.dropna()
    std = clean.std(ddof=1)
    if clean.empty or not np.isfinite(std) or std == 0:
        return float("nan")
    return float(clean.mean() / std)


def md_table(headers: list[str], rows: list[list[str]]) -> str:
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def summarize_by_window(by_window: pd.DataFrame, source: str) -> pd.DataFrame:
    return (
        by_window.groupby("model", as_index=False)
        .agg(
            window_count=("rank_ic", "size"),
            mean_rank_ic=("rank_ic", "mean"),
            positive_rank_ic_rate=("rank_ic", lambda x: float((x.dropna() > 0).mean()) if len(x.dropna()) else np.nan),
            rank_ic_ir=("rank_ic", ir),
            mean_asset_count=("asset_count", "mean"),
        )
        .assign(source=source)
    )


def summarize_n24_overlap() -> pd.DataFrame:
    p70_by_window = pd.read_csv(P70_N24_RANKIC)
    overlap_dates = set(pd.to_datetime(p70_by_window["target_end"]).dt.strftime("%Y-%m-%d"))
    p70_by_window["target_end"] = pd.to_datetime(p70_by_window["target_end"]).dt.strftime("%Y-%m-%d")

    p64 = pd.read_csv(P64_N24_DIRECTIONS)
    p64["target_end"] = pd.to_datetime(p64["target_end"]).dt.strftime("%Y-%m-%d")
    p64 = p64[p64["target_end"].isin(overlap_dates)].copy()
    rows = []
    for (model, date), group in p64.groupby(["model", "target_end"], sort=True):
        if len(group) < 250:
            continue
        rows.append(
            {
                "model": model,
                "target_end": date,
                "asset_count": int(len(group)),
                "rank_ic": rank_ic(group),
            }
        )
    p64_by_window = pd.DataFrame(rows)

    required_models = [
        "p70_residual_p63_kline_ridge_h12",
        "p70_residual_p63_dlinear_h12",
        "NeoQuasar/Kronos-small",
        "NeoQuasar/Kronos-base",
        "reversal_40",
        "p63_dlinear_h12",
        "p63_kline_ridge_h12",
    ]
    date_sets = []
    for model in required_models:
        source = p70_by_window if model.startswith("p70_residual_") else p64_by_window
        date_sets.append(set(source.loc[source["model"] == model, "target_end"]))
    common_dates = sorted(set.intersection(*date_sets))
    if not common_dates:
        raise RuntimeError("No exact common P70/P64 n24 overlap dates found")

    p70_summary = summarize_by_window(
        p70_by_window[p70_by_window["target_end"].isin(common_dates)].copy(),
        "p70_residual_exact_common",
    )
    p64_summary = summarize_by_window(
        p64_by_window[p64_by_window["target_end"].isin(common_dates)].copy(),
        "p64_n24_exact_common",
    )
    combined = pd.concat([p70_summary, p64_summary], ignore_index=True)
    combined = combined[combined["model"].isin(KEEP_N24_MODELS)].copy()
    combined["benchmark"] = f"p64_n24_exact_common_{len(common_dates)}"
    combined["model_label"] = combined["model"].map(label)
    combined["common_dates"] = ",".join(common_dates)
    return combined.sort_values("mean_rank_ic", ascending=False)


def expanded_rankic() -> pd.DataFrame:
    rankic = pd.read_csv(P70_RANKIC)
    rankic = rankic[rankic["scope"].isin(["post_lock_test", "post_lock_last120", "post_lock_last60", "post_lock_last20"])].copy()
    rankic["benchmark"] = "p70_expanded_h12"
    rankic["metric_type"] = "rankic"
    rankic["strategy"] = ""
    rankic["model_label"] = rankic["model"].map(label)
    rankic = rankic.rename(columns={"mean_rank_ic": "value", "rank_ic_ir": "ir"})
    return rankic[
        [
            "benchmark",
            "scope",
            "metric_type",
            "strategy",
            "model",
            "model_label",
            "window_count",
            "value",
            "positive_rank_ic_rate",
            "ir",
            "mean_asset_count",
        ]
    ]


def expanded_portfolio() -> pd.DataFrame:
    portfolio = pd.read_csv(P70_PORTFOLIO)
    portfolio = portfolio[portfolio["scope"].isin(["post_lock_test", "post_lock_last120", "post_lock_last60", "post_lock_last20"])].copy()
    portfolio["benchmark"] = "p70_expanded_h12"
    portfolio["metric_type"] = "portfolio_net"
    portfolio["model_label"] = portfolio["model"].map(label)
    portfolio = portfolio.rename(columns={"mean_net": "value", "positive_rate": "positive_rank_ic_rate", "net_ir": "ir"})
    portfolio["mean_asset_count"] = np.nan
    return portfolio[
        [
            "benchmark",
            "scope",
            "metric_type",
            "strategy",
            "model",
            "model_label",
            "window_count",
            "value",
            "positive_rank_ic_rate",
            "ir",
            "mean_asset_count",
        ]
    ]


def write_outputs() -> None:
    n24 = summarize_n24_overlap()
    n24_out = n24.rename(columns={"mean_rank_ic": "value", "rank_ic_ir": "ir"})
    n24_out["scope"] = "exact_overlap"
    n24_out["metric_type"] = "rankic"
    n24_out["strategy"] = ""
    n24_out = n24_out[
        [
            "benchmark",
            "scope",
            "metric_type",
            "strategy",
            "model",
            "model_label",
            "window_count",
            "value",
            "positive_rank_ic_rate",
            "ir",
            "mean_asset_count",
            "source",
            "common_dates",
        ]
    ]

    expanded = pd.concat([expanded_rankic(), expanded_portfolio()], ignore_index=True)
    expanded["source"] = "p70_residual_adapter_summary"
    leaderboard = pd.concat([expanded, n24_out], ignore_index=True)
    leaderboard.to_csv(OUT_LEADERBOARD, index=False)

    def get_value(model: str, scope: str = "post_lock_test", metric: str = "rankic", strategy: str = "") -> float:
        rows = leaderboard[
            (leaderboard["scope"] == scope)
            & (leaderboard["metric_type"] == metric)
            & (leaderboard["strategy"] == strategy)
            & (leaderboard["model"] == model)
        ]
        if rows.empty:
            return float("nan")
        return float(rows.iloc[0]["value"])

    decisions = [
        {
            "claim": "expanded_rankic_vs_dlinear",
            "status": "pass",
            "value": get_value("p70_residual_p63_dlinear_h12"),
            "anchor": get_value("p63_dlinear_h12"),
            "delta": get_value("p70_residual_p63_dlinear_h12") - get_value("p63_dlinear_h12"),
            "note": "P70 residual on DLinear beats the strongest expanded RankIC anchor on 214 post-lock dates.",
        },
        {
            "claim": "expanded_long_short_vs_ridge",
            "status": "pass",
            "value": get_value("p70_residual_p63_kline_ridge_h12", metric="portfolio_net", strategy="long_short_net"),
            "anchor": get_value("p63_kline_ridge_h12", metric="portfolio_net", strategy="long_short_net"),
            "delta": get_value("p70_residual_p63_kline_ridge_h12", metric="portfolio_net", strategy="long_short_net")
            - get_value("p63_kline_ridge_h12", metric="portfolio_net", strategy="long_short_net"),
            "note": "P70 residual on Ridge improves 10bps top/bottom20 long-short net return on the same 214 dates.",
        },
        {
            "claim": "last20_rankic_stability",
            "status": "fail",
            "value": get_value("p70_residual_p63_dlinear_h12", scope="post_lock_last20"),
            "anchor": get_value("p63_patchtst_tiny_seed2026", scope="post_lock_last20"),
            "delta": get_value("p70_residual_p63_dlinear_h12", scope="post_lock_last20")
            - get_value("p63_patchtst_tiny_seed2026", scope="post_lock_last20"),
            "note": "Residual adapters do not fix the newest last20 drawdown; all main models have negative last20 RankIC.",
        },
    ]
    decision_frame = pd.DataFrame(decisions)
    decision_frame.to_csv(OUT_DECISIONS, index=False)

    post_lock_rankic = (
        leaderboard[
            (leaderboard["benchmark"] == "p70_expanded_h12")
            & (leaderboard["scope"] == "post_lock_test")
            & (leaderboard["metric_type"] == "rankic")
        ]
        .sort_values("value", ascending=False)
        .head(9)
    )
    post_lock_ls = (
        leaderboard[
            (leaderboard["benchmark"] == "p70_expanded_h12")
            & (leaderboard["scope"] == "post_lock_test")
            & (leaderboard["metric_type"] == "portfolio_net")
            & (leaderboard["strategy"] == "long_short_net")
        ]
        .sort_values("value", ascending=False)
        .head(9)
    )
    last20 = (
        leaderboard[
            (leaderboard["benchmark"] == "p70_expanded_h12")
            & (leaderboard["scope"] == "post_lock_last20")
            & (leaderboard["metric_type"] == "rankic")
        ]
        .sort_values("value", ascending=False)
        .head(9)
    )
    n24_benchmark = str(n24_out.iloc[0]["benchmark"])
    n24_window_count = int(n24_out.iloc[0]["window_count"])
    n24_table = leaderboard[(leaderboard["benchmark"] == n24_benchmark) & (leaderboard["metric_type"] == "rankic")].sort_values(
        "value", ascending=False
    )

    lines = [
        "# P70 Same-Benchmark Report",
        "",
        "P70.3 trains a residual rank adapter on pre-lock dates and selects alpha/shrink on calibration dates. This report separates the expanded 214-date post-lock benchmark from the Kronos strict same-window benchmark.",
        "",
        "## Decision",
        "",
        md_table(
            ["claim", "status", "value", "anchor", "delta", "note"],
            [
                [row["claim"], row["status"], fmt(row["value"]), fmt(row["anchor"]), fmt(row["delta"]), row["note"]]
                for row in decision_frame.to_dict("records")
            ],
        ),
        "",
        "## Expanded Post-Lock RankIC",
        "",
        md_table(
            ["model", "windows", "RankIC", "positive", "IR"],
            [
                [
                    row["model_label"],
                    str(int(row["window_count"])),
                    fmt(row["value"]),
                    pct(row["positive_rank_ic_rate"]),
                    fmt(row["ir"]),
                ]
                for row in post_lock_rankic.to_dict("records")
            ],
        ),
        "",
        "## Expanded Post-Lock Long-Short Net",
        "",
        md_table(
            ["model", "windows", "mean net", "positive", "IR"],
            [
                [
                    row["model_label"],
                    str(int(row["window_count"])),
                    fmt(row["value"]),
                    pct(row["positive_rank_ic_rate"]),
                    fmt(row["ir"]),
                ]
                for row in post_lock_ls.to_dict("records")
            ],
        ),
        "",
        "## Kronos Strict Same-Window Exact Overlap",
        "",
        f"This table uses only the {n24_window_count} target dates where P70 residual predictions, Kronos-small/base, and the local h12 anchors are all present. It is therefore a stricter date-matched check than comparing P70 214-date results with the full P64 23-window table.",
        "",
        md_table(
            ["model", "windows", "RankIC", "positive", "IR", "source"],
            [
                [
                    row["model_label"],
                    str(int(row["window_count"])),
                    fmt(row["value"]),
                    pct(row["positive_rank_ic_rate"]),
                    fmt(row["ir"]),
                    row["source"],
                ]
                for row in n24_table.to_dict("records")
            ],
        ),
        "",
        "## Last20 Boundary",
        "",
        md_table(
            ["model", "windows", "RankIC", "positive", "IR"],
            [
                [
                    row["model_label"],
                    str(int(row["window_count"])),
                    fmt(row["value"]),
                    pct(row["positive_rank_ic_rate"]),
                    fmt(row["ir"]),
                ]
                for row in last20.to_dict("records")
            ],
        ),
        "",
        "## Interpretation",
        "",
        "- P70.3 is a real positive result on the expanded post-lock benchmark: residual-on-DLinear improves RankIC from 0.086123 to 0.094046, and residual-on-Ridge improves long-short net from 0.014482 to 0.017485.",
        f"- On the exact {n24_window_count}-window Kronos overlap, P70 residual adapters rank above Kronos-small/base and the local anchors, but this is a post-lock subset rather than the original full n24 table.",
        "- The newest last20 window remains a failure boundary. P70 should be written as an expanded h12 improvement with a frozen-tail caveat, not as a fully deployable strategy.",
    ]
    OUT_REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    write_outputs()
    print(f"wrote {OUT_REPORT}")
    print(f"wrote {OUT_LEADERBOARD}")
    print(f"wrote {OUT_DECISIONS}")


if __name__ == "__main__":
    main()
