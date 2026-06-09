from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="P33.3 cost-aware selector for board-neutral HGB/MoE outputs.")
    parser.add_argument(
        "--summary",
        default=str(PROJECT_ROOT / "results" / "metrics" / "p33_board_neutral_moe_summary.csv"),
    )
    parser.add_argument(
        "--rankic",
        default=str(PROJECT_ROOT / "results" / "metrics" / "p33_board_neutral_moe_rankic_by_date.csv"),
    )
    parser.add_argument(
        "--portfolio",
        default=str(PROJECT_ROOT / "results" / "metrics" / "p33_board_neutral_moe_portfolio_by_date.csv"),
    )
    parser.add_argument("--frozen-tail-dates", type=int, default=252)
    parser.add_argument("--neutral-tolerance", type=float, default=0.0)
    parser.add_argument(
        "--selection-output",
        default=str(PROJECT_ROOT / "results" / "metrics" / "p33_cost_aware_board_selector_selection.csv"),
    )
    parser.add_argument(
        "--audit-output",
        default=str(PROJECT_ROOT / "results" / "metrics" / "p33_cost_aware_board_selector_audit.csv"),
    )
    parser.add_argument(
        "--report-output",
        default=str(PROJECT_ROOT / "results" / "metrics" / "p33_cost_aware_board_selector_report.md"),
    )
    return parser.parse_args()


def summarize_period(rankic: pd.DataFrame, portfolio: pd.DataFrame, period: str) -> pd.DataFrame:
    rankic_summary = (
        rankic.groupby(["horizon", "model", "metric"], as_index=False)
        .agg(rankic_mean=("rankic", "mean"), positive_rate=("rankic", lambda values: float((values > 0).mean())))
        .pivot(index=["horizon", "model"], columns="metric", values=["rankic_mean", "positive_rate"])
    )
    rankic_summary.columns = [f"{left}_{right}" for left, right in rankic_summary.columns]
    rankic_summary = rankic_summary.reset_index()
    portfolio_summary = (
        portfolio.groupby(["horizon", "model"], as_index=False)
        .agg(
            mean_top_minus_bottom_return=("top_minus_bottom_return", "mean"),
            mean_net_long_only_return=("net_long_only_return", "mean"),
            mean_turnover=("turnover", "mean"),
            dates=("date", "nunique"),
        )
    )
    out = rankic_summary.merge(portfolio_summary, on=["horizon", "model"], how="outer")
    out.insert(0, "period", period)
    return out


def frozen_tail_frames(rankic: pd.DataFrame, portfolio: pd.DataFrame, tail_dates: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    dates = sorted(rankic["date"].dropna().unique())[-tail_dates:]
    return rankic[rankic["date"].isin(dates)].copy(), portfolio[portfolio["date"].isin(dates)].copy()


def select_models(summary: pd.DataFrame, neutral_tolerance: float) -> pd.DataFrame:
    rows: list[dict] = []
    for horizon, group in summary.groupby("horizon", sort=True):
        ridge = group[group["model"] == "ridge"].iloc[0]
        neutral_floor = ridge["board_neutral_rankic_mean"] - neutral_tolerance
        eligible = group[group["board_neutral_rankic_mean"] >= neutral_floor].copy()
        if eligible.empty:
            eligible = group[group["model"] == "ridge"].copy()
        selected = eligible.sort_values(
            ["mean_net_long_only_return", "board_neutral_rankic_mean", "raw_rankic_mean"],
            ascending=[False, False, False],
        ).iloc[0]
        best_rankic = group.sort_values("board_neutral_rankic_mean", ascending=False).iloc[0]
        rows.append(
            {
                "horizon": horizon,
                "selected_model": selected["model"],
                "selection_rule": "max net long-only among models with board-neutral RankIC >= ridge",
                "ridge_board_neutral_rankic": ridge["board_neutral_rankic_mean"],
                "selected_board_neutral_rankic": selected["board_neutral_rankic_mean"],
                "best_rankic_model": best_rankic["model"],
                "best_board_neutral_rankic": best_rankic["board_neutral_rankic_mean"],
                "ridge_net_long_only": ridge["mean_net_long_only_return"],
                "selected_net_long_only": selected["mean_net_long_only_return"],
                "selected_turnover": selected["mean_turnover"],
                "selected_top_minus_bottom": selected["mean_top_minus_bottom_return"],
            }
        )
    return pd.DataFrame(rows)


def write_report(selection: pd.DataFrame, audit: pd.DataFrame, args: argparse.Namespace) -> None:
    path = Path(args.report_output)
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# P33.3 Cost-aware Board Selector",
        "",
        "目的：在 P33 的 Ridge / Global HGB / Board MoE 中，选择更适合部署的 horizon-specific 模型。",
        "",
        "规则：先要求 board-neutral RankIC 不低于 Ridge，再优先选择 mean net long-only return 更高的模型。",
        "",
        "## Selection",
        "",
        selection.to_markdown(index=False, floatfmt=".6f"),
        "",
        "## Audit",
        "",
        audit[
            [
                "period",
                "horizon",
                "model",
                "rankic_mean_board_neutral_rankic",
                "rankic_mean_raw_rankic",
                "mean_net_long_only_return",
                "mean_turnover",
            ]
        ].sort_values(["period", "horizon", "model"]).to_markdown(index=False, floatfmt=".6f"),
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    summary = pd.read_csv(args.summary)
    rankic = pd.read_csv(args.rankic, parse_dates=["date"])
    portfolio = pd.read_csv(args.portfolio, parse_dates=["date"])
    frozen_rankic, frozen_portfolio = frozen_tail_frames(rankic, portfolio, args.frozen_tail_dates)
    audit = pd.concat(
        [
            summarize_period(rankic, portfolio, "all_test"),
            summarize_period(frozen_rankic, frozen_portfolio, f"frozen_tail_{args.frozen_tail_dates}"),
        ],
        ignore_index=True,
    )
    selection = select_models(summary, args.neutral_tolerance)
    selection_path = Path(args.selection_output)
    audit_path = Path(args.audit_output)
    selection_path.parent.mkdir(parents=True, exist_ok=True)
    selection.to_csv(selection_path, index=False)
    audit.to_csv(audit_path, index=False)
    write_report(selection, audit, args)
    print(f"Saved selection: {selection_path}")
    print(f"Saved audit: {audit_path}")
    print(f"Saved report: {args.report_output}")
    print(selection.to_string(index=False))


if __name__ == "__main__":
    main()
