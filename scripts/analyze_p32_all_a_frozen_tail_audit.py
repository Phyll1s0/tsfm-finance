from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="P32 frozen-tail audit for P30/P31/P31b all-A outputs.")
    parser.add_argument(
        "--p31b-rankic",
        default=str(PROJECT_ROOT / "results" / "metrics" / "p31b_all_a_nonlinear_residual_3000_rankic_by_date.csv"),
    )
    parser.add_argument(
        "--p31b-portfolio",
        default=str(PROJECT_ROOT / "results" / "metrics" / "p31b_all_a_nonlinear_residual_3000_portfolio_by_date.csv"),
    )
    parser.add_argument("--frozen-tail-dates", type=int, default=252)
    parser.add_argument(
        "--summary-output",
        default=str(PROJECT_ROOT / "results" / "metrics" / "p32_all_a_frozen_tail_audit_summary.csv"),
    )
    parser.add_argument(
        "--report-output",
        default=str(PROJECT_ROOT / "results" / "metrics" / "p32_all_a_frozen_tail_audit_report.md"),
    )
    return parser.parse_args()


def summarize(rankic: pd.DataFrame, portfolio: pd.DataFrame, period: str) -> pd.DataFrame:
    rankic_summary = (
        rankic.groupby(["horizon", "model"], as_index=False)
        .agg(
            rankic_mean=("rankic", "mean"),
            rankic_positive_rate=("rankic", lambda values: float((values > 0).mean())),
            rankic_dates=("date", "nunique"),
        )
    )
    portfolio_summary = (
        portfolio.groupby(["horizon", "model"], as_index=False)
        .agg(
            mean_top_minus_bottom_return=("top_minus_bottom_return", "mean"),
            mean_net_long_only_return=("net_long_only_return", "mean"),
            mean_turnover=("turnover", "mean"),
            portfolio_dates=("date", "nunique"),
        )
    )
    out = rankic_summary.merge(portfolio_summary, on=["horizon", "model"], how="outer")
    out.insert(0, "period", period)
    return out


def write_report(summary: pd.DataFrame, args: argparse.Namespace) -> None:
    path = Path(args.report_output)
    path.parent.mkdir(parents=True, exist_ok=True)
    best = (
        summary.sort_values(["period", "horizon", "rankic_mean"], ascending=[True, True, False])
        .groupby(["period", "horizon"], as_index=False)
        .head(1)
        .sort_values(["period", "horizon"])
    )
    lines = [
        "# P32 All-A Frozen Tail Audit",
        "",
        f"Frozen tail dates: `{args.frozen_tail_dates}`",
        "",
        "## Best By Period/Horizon",
        "",
        best[
            [
                "period",
                "horizon",
                "model",
                "rankic_mean",
                "rankic_positive_rate",
                "mean_top_minus_bottom_return",
                "mean_net_long_only_return",
            ]
        ].to_markdown(index=False, floatfmt=".6f"),
        "",
        "## Full Summary",
        "",
        summary[
            [
                "period",
                "horizon",
                "model",
                "rankic_mean",
                "rankic_positive_rate",
                "mean_top_minus_bottom_return",
                "mean_net_long_only_return",
                "mean_turnover",
            ]
        ].sort_values(["period", "horizon", "model"]).to_markdown(index=False, floatfmt=".6f"),
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    rankic = pd.read_csv(args.p31b_rankic, parse_dates=["date"])
    portfolio = pd.read_csv(args.p31b_portfolio, parse_dates=["date"])
    frozen_dates = sorted(rankic["date"].dropna().unique())[-args.frozen_tail_dates :]
    frozen_rankic = rankic[rankic["date"].isin(frozen_dates)].copy()
    frozen_portfolio = portfolio[portfolio["date"].isin(frozen_dates)].copy()
    summary = pd.concat(
        [
            summarize(rankic, portfolio, "all_test"),
            summarize(frozen_rankic, frozen_portfolio, f"frozen_tail_{args.frozen_tail_dates}"),
        ],
        ignore_index=True,
    )
    summary_path = Path(args.summary_output)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(summary_path, index=False)
    write_report(summary, args)
    print(f"Saved summary: {summary_path}")
    print(f"Saved report: {args.report_output}")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
