from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(PROJECT_ROOT / ".cache" / "matplotlib"))

import pandas as pd

METRICS = PROJECT_ROOT / "results" / "metrics"
OUT_REPORT = METRICS / "unified_benchmark_cards_2026-06-03.md"
OUT_SUMMARY = METRICS / "unified_benchmark_cards_2026-06-03_summary.csv"


def fmt(value: object) -> str:
    if value is None or pd.isna(value):
        return "nan"
    if isinstance(value, (int, str)):
        return str(value)
    return f"{float(value):.6f}"


def table(data: pd.DataFrame, columns: list[str]) -> str:
    if data.empty:
        return "(empty)"
    lines = ["|" + "|".join(columns) + "|", "|" + "|".join(["---"] * len(columns)) + "|"]
    for _, row in data[columns].iterrows():
        lines.append("|" + "|".join(fmt(row[col]) for col in columns) + "|")
    return "\n".join(lines)


def card_a() -> tuple[pd.DataFrame, list[dict[str, object]]]:
    path = METRICS / "monash_bitcoin_chronos_small_vs_timesfm_1p0_h30_tail4_common_summary.csv"
    data = pd.read_csv(path)
    out = data[
        [
            "model",
            "window_count",
            "mean_scaled_mae_vs_random_walk",
            "median_scaled_mae_vs_random_walk",
            "improvement_vs_random_walk_pct",
        ]
    ].sort_values("mean_scaled_mae_vs_random_walk")
    rows = [
        {
            "card": "A",
            "metric": "best_mean_scaled_mae_vs_random_walk",
            "model": out.iloc[0]["model"],
            "value": float(out.iloc[0]["mean_scaled_mae_vs_random_walk"]),
            "note": "lower is better; common Monash Bitcoin windows",
        }
    ]
    return out, rows


def card_b() -> tuple[pd.DataFrame, list[dict[str, object]]]:
    path = METRICS / "p1_expanded_h12_finlite_vs_kronos_mini_robustness_summary.csv"
    data = pd.read_csv(path)
    cols = [
        "universe",
        "candidate_model",
        "common_windows",
        "baseline_mean_rank_ic",
        "candidate_mean_rank_ic",
        "mean_diff_rank_ic",
        "rank_ic_block_ci_low",
        "rank_ic_block_ci_high",
    ]
    out = data[cols].sort_values(["universe", "candidate_mean_rank_ic"], ascending=[True, False])
    rows = [
        {
            "card": "B",
            "metric": "best_candidate_mean_rankic",
            "model": out.iloc[0]["candidate_model"],
            "value": float(out.iloc[0]["candidate_mean_rank_ic"]),
            "note": f"{out.iloc[0]['universe']} h12 same-window vs Kronos-mini",
        }
    ]
    return out, rows


def card_c() -> tuple[pd.DataFrame, list[dict[str, object]]]:
    p25_windows = pd.read_csv(METRICS / "p25_frozen_aware_calibration_window_rankic.csv")
    p21c = pd.read_csv(METRICS / "p21c_rank_ensemble_selection.csv")
    p21c = p21c[p21c["selection_scope"] == "locked_p19c_seed_rank_ensemble"].copy()
    p21c_out = p21c[
        [
            "horizon",
            "family",
            "config",
            "mean_rankic",
            "median_rankic",
            "positive_rate",
            "long_short",
            "window_count",
            "selection_reason",
        ]
    ].copy()
    p21c_out["stage"] = "P21c baseline"
    p21c_out["candidate"] = p21c_out["config"]
    p21c_out["frozen_rankic"] = [
        float(
            p25_windows[
                (p25_windows["model"] == f"p21c_locked_p19c_seed_rank_ensemble_h{int(horizon)}")
                & (p25_windows["period"] == "frozen")
            ]["rank_ic"].mean()
        )
        for horizon in p21c_out["horizon"]
    ]

    p25_selection = pd.read_csv(METRICS / "p25_frozen_aware_calibration_selection.csv")
    p25_rows = []
    for _, row in p25_selection.iterrows():
        horizon = int(row["horizon"])
        model = f"p25_selected_frozen_aware_h{horizon}"
        windows = p25_windows[p25_windows["model"] == model].copy()
        frozen = windows[windows["period"] == "frozen"].copy()
        p25_rows.append(
            {
                "horizon": horizon,
                "family": "P25 frozen-aware calibration",
                "config": model,
                "mean_rankic": float(windows["rank_ic"].mean()),
                "median_rankic": float(windows["rank_ic"].median()),
                "positive_rate": float((windows["rank_ic"] > 0).mean()),
                "long_short": float(windows["long_short_spread"].mean()),
                "window_count": int(len(windows)),
                "selection_reason": str(row["selection_policy"]),
                "stage": "P25 selected",
                "candidate": str(row["candidate"]),
                "frozen_rankic": float(frozen["rank_ic"].mean()),
            }
        )
    p25_out = pd.DataFrame(p25_rows)
    out = pd.concat([p21c_out, p25_out], ignore_index=True).sort_values(["stage", "horizon"])
    macro = float(p25_out["mean_rankic"].mean())
    rows = [
        {
            "card": "C",
            "metric": "p25_macro_rankic",
            "model": "P25 frozen-aware calibration",
            "value": macro,
            "note": "P21c experts plus horizon-specific theme calibration selected by pseudo-frozen validation",
        }
    ]
    return out, rows


def card_d() -> tuple[pd.DataFrame, list[dict[str, object]]]:
    p22 = pd.read_csv(METRICS / "p22_frozen_external_validation_summary.csv")
    p20 = pd.read_csv(METRICS / "p20_constrained_token_gate_risk_personal_watchlist_etf_retention.csv")
    p26b = pd.read_csv(METRICS / "p26b_cost_aware_deployment_backtest_summary.csv")
    p22_focus = p22[p22["period"] == "frozen"].copy()
    p22_focus["audit"] = "p22_frozen_external"
    p22_focus["actual_strategy"] = ""
    p22_focus["mean_net_holding_return"] = pd.NA
    p22_focus["annualized_net_return_approx"] = pd.NA
    p22_focus["max_drawdown_approx"] = pd.NA
    p22_focus = p22_focus.rename(
        columns={
            "model": "final_model",
            "mean_rankic": "raw_rankic",
        }
    )
    for column in ["theme_neutral_rankic", "theme_selection_rankic"]:
        if column not in p22_focus.columns:
            p22_focus[column] = pd.NA
    d_cols = [
        "audit",
        "market",
        "horizon",
        "final_model",
        "raw_rankic",
        "theme_neutral_rankic",
        "theme_selection_rankic",
        "actual_strategy",
        "mean_net_holding_return",
        "annualized_net_return_approx",
        "max_drawdown_approx",
    ]
    p22_focus = p22_focus[d_cols]

    p20_focus = p20[p20["model"].str.contains("p20_token_risk_gate")].copy()
    p20_focus["market"] = "personal_watchlist_etf"
    p20_focus["audit"] = "token_risk_gate"
    p20_focus["actual_strategy"] = ""
    p20_focus["mean_net_holding_return"] = pd.NA
    p20_focus["annualized_net_return_approx"] = pd.NA
    p20_focus["max_drawdown_approx"] = pd.NA
    p20_focus = p20_focus.rename(
        columns={
            "raw_asset": "raw_rankic",
            "theme_neutral_asset": "theme_neutral_rankic",
            "theme_selection": "theme_selection_rankic",
        }
    )
    p20_focus = p20_focus[
        [
            "audit",
            "market",
            "horizon",
            "model",
            "raw_rankic",
            "theme_neutral_rankic",
            "theme_selection_rankic",
            "actual_strategy",
            "mean_net_holding_return",
            "annualized_net_return_approx",
            "max_drawdown_approx",
        ]
    ].rename(columns={"model": "final_model"})

    p26b_focus = p26b[
        (p26b["mode"] == "nonoverlap")
        & (p26b["period_scope"] == "frozen")
        & (p26b["cost_bps"] == 10.0)
        & (p26b["model_label"] == "P26b cost-aware deployment selector")
    ].copy()
    p26b_focus["audit"] = "cost_aware_paper_trading"
    p26b_focus["market"] = "personal_watchlist_etf"
    p26b_focus["final_model"] = p26b_focus["model_label"]
    p26b_focus["raw_rankic"] = pd.NA
    p26b_focus["theme_neutral_rankic"] = pd.NA
    p26b_focus["theme_selection_rankic"] = pd.NA
    p26b_focus["actual_strategy"] = p26b_focus["strategy"]
    p26b_focus = p26b_focus[d_cols]

    out = pd.concat([p22_focus, p20_focus, p26b_focus], ignore_index=True)
    best_rankic = out.dropna(subset=["raw_rankic"]).sort_values("raw_rankic", ascending=False).iloc[0]
    p26b_h20_long_only = p26b_focus[
        (p26b_focus["horizon"] == 20) & (p26b_focus["actual_strategy"] == "long_only_top5")
    ].copy()
    rows = [
        {
            "card": "D",
            "metric": "best_frozen_or_gate_raw_rankic",
            "model": best_rankic["final_model"],
            "value": float(best_rankic["raw_rankic"]),
            "note": "frozen/theme-neutral/token-gate audit table",
        },
        {
            "card": "D",
            "metric": "p26b_h20_frozen_long_only_net",
            "model": "P26b cost-aware deployment selector",
            "value": float(p26b_h20_long_only["mean_net_holding_return"].iloc[0]),
            "note": "10 bps non-overlap frozen actual-style h20 Top-5 net return",
        }
    ]
    return out, rows


def main() -> None:
    sections = []
    summary_rows: list[dict[str, object]] = []
    a, rows = card_a()
    summary_rows.extend(rows)
    b, rows = card_b()
    summary_rows.extend(rows)
    c, rows = card_c()
    summary_rows.extend(rows)
    d, rows = card_d()
    summary_rows.extend(rows)
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(OUT_SUMMARY, index=False)

    sections.extend(
        [
            "# Unified Benchmark Cards",
            "",
            "生成日期：2026-06-03",
            "",
            "## Executive Summary",
            "",
            table(summary, ["card", "metric", "model", "value", "note"]),
            "",
            "## Card A: Monash Bitcoin Forecasting",
            "",
            "通用 TSFM 评估口径，指标是 scaled MAE vs random walk，越低越好。",
            "",
            table(
                a,
                [
                    "model",
                    "window_count",
                    "mean_scaled_mae_vs_random_walk",
                    "median_scaled_mae_vs_random_walk",
                    "improvement_vs_random_walk_pct",
                ],
            ),
            "",
            "## Card B: Kronos Same-window H12",
            "",
            "金融 K-line foundation baseline 对照，指标是同窗口 RankIC。",
            "",
            table(
                b,
                [
                    "universe",
                    "candidate_model",
                    "common_windows",
                    "baseline_mean_rank_ic",
                    "candidate_mean_rank_ic",
                    "mean_diff_rank_ic",
                    "rank_ic_block_ci_low",
                    "rank_ic_block_ci_high",
                ],
            ),
            "",
            "## Card C: FinLite Horizon Suite",
            "",
            "当前主结果是 P25 frozen-aware calibration；它固定 P21c horizon 专家，只做 horizon-specific theme calibration，并用 pseudo-frozen validation 选择校准方式。",
            "",
            table(
                c,
                [
                    "stage",
                    "horizon",
                    "family",
                    "candidate",
                    "mean_rankic",
                    "frozen_rankic",
                    "median_rankic",
                    "positive_rate",
                    "long_short",
                    "window_count",
                    "selection_reason",
                ],
            ),
            "",
            "## Card D: Frozen / Theme-neutral / Cost-aware Audit",
            "",
            "金融可信度审计，检查 frozen、theme-neutral、token gate guardrail 和 10 bps 实际盘风格回测。",
            "",
            table(
                d,
                [
                    "audit",
                    "market",
                    "horizon",
                    "final_model",
                    "raw_rankic",
                    "theme_neutral_rankic",
                    "theme_selection_rankic",
                    "actual_strategy",
                    "mean_net_holding_return",
                    "annualized_net_return_approx",
                    "max_drawdown_approx",
                ],
            ),
            "",
            "## Reading Rule",
            "",
            "Card A 的 scaled MAE、Card B/C 的 RankIC、Card D 的审计指标不能混成一个胜负表。最终报告中应分别说明：通用 TSFM baseline 很强；K-line adapter 在同窗口金融排序上有均值优势；P25 是当前 Card C 最强 RankIC 组合；P26b 是 cost-aware deployment 组合；P20 是 guardrail 创新而非主收益模型。",
        ]
    )
    OUT_REPORT.write_text("\n".join(sections) + "\n", encoding="utf-8")
    print(f"Saved summary: {OUT_SUMMARY}")
    print(f"Saved report: {OUT_REPORT}")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
