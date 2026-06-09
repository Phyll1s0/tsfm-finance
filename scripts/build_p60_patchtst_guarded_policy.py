from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
METRICS = PROJECT_ROOT / "results" / "metrics"

SUMMARY = METRICS / "p60_patchtst_investment_audit_summary.csv"
OUT_POLICY_ROWS = METRICS / "p60_patchtst_guarded_policy_rows.csv"
OUT_POLICY_SUMMARY = METRICS / "p60_patchtst_guarded_policy_summary.csv"
OUT_REPORT = METRICS / "p60_patchtst_guarded_policy_report.md"


POLICIES = {
    "research_all_long_short": {
        5: "long_short_top_bottom20",
        20: "long_short_top_bottom20",
        30: "long_short_top_bottom20",
    },
    "guarded_h5_h30_long_only": {
        5: "long_only_top20",
        20: "long_short_top_bottom20",
        30: "long_only_top20",
    },
    "conservative_all_long_only": {
        5: "long_only_top20",
        20: "long_only_top20",
        30: "long_only_top20",
    },
}


def fmt(value: object, digits: int = 6) -> str:
    if value is None or pd.isna(value):
        return "nan"
    if isinstance(value, (float, np.floating)):
        return f"{float(value):.{digits}g}"
    return str(value)


def markdown_table(frame: pd.DataFrame, columns: list[str]) -> str:
    if frame.empty:
        return "(empty)"
    lines = ["|" + "|".join(columns) + "|", "|" + "|".join(["---"] * len(columns)) + "|"]
    for _, row in frame[columns].iterrows():
        lines.append("|" + "|".join(fmt(row[col]) for col in columns) + "|")
    return "\n".join(lines)


def load_focus() -> pd.DataFrame:
    frame = pd.read_csv(SUMMARY)
    focus = frame[
        (frame["mode"].astype(str) == "nonoverlap")
        & (frame["cost_bps"].astype(float) == 10.0)
        & (frame["model_label"].astype(str) == "horizon_capacity_selector")
        & (frame["period_scope"].astype(str).isin(["all", "frozen_tail_120"]))
    ].copy()
    if focus.empty:
        raise RuntimeError("No P60.2e horizon_capacity_selector rows found.")
    return focus


def build_policy_rows(focus: pd.DataFrame) -> pd.DataFrame:
    rows: list[pd.Series] = []
    for policy_name, strategy_by_horizon in POLICIES.items():
        for period_scope in ["all", "frozen_tail_120"]:
            for horizon, strategy in strategy_by_horizon.items():
                match = focus[
                    (focus["period_scope"].astype(str) == period_scope)
                    & (focus["horizon"].astype(int) == int(horizon))
                    & (focus["strategy"].astype(str) == strategy)
                ]
                if match.empty:
                    raise RuntimeError(f"missing row for {policy_name=} {period_scope=} h{horizon} {strategy=}")
                row = match.iloc[0].copy()
                row["policy"] = policy_name
                rows.append(row)
    out = pd.DataFrame(rows)
    return out


def summarize_policy(rows: pd.DataFrame) -> pd.DataFrame:
    summary_rows: list[dict[str, object]] = []
    for (policy, period_scope), group in rows.groupby(["policy", "period_scope"], sort=True):
        summary_rows.append(
            {
                "policy": policy,
                "period_scope": period_scope,
                "horizon_count": int(group["horizon"].nunique()),
                "mean_net_holding_return": float(group["mean_net_holding_return"].mean()),
                "mean_annualized_net_return_approx": float(group["annualized_net_return_approx"].mean()),
                "mean_net_sharpe_approx": float(group["net_sharpe_approx"].mean()),
                "worst_max_drawdown_approx": float(group["max_drawdown_approx"].min()),
                "min_positive_period_rate": float(group["positive_period_rate"].min()),
                "negative_horizon_count": int((group["mean_net_holding_return"] <= 0).sum()),
                "selected_strategies": "; ".join(
                    f"h{int(row['horizon'])}:{row['strategy']}" for _, row in group.sort_values("horizon").iterrows()
                ),
            }
        )
    return pd.DataFrame(summary_rows)


def write_report(rows: pd.DataFrame, summary: pd.DataFrame) -> None:
    focus_cols = [
        "policy",
        "period_scope",
        "horizon",
        "strategy",
        "window_count",
        "mean_net_holding_return",
        "annualized_net_return_approx",
        "net_sharpe_approx",
        "max_drawdown_approx",
        "positive_period_rate",
    ]
    summary_cols = [
        "policy",
        "period_scope",
        "mean_net_holding_return",
        "mean_annualized_net_return_approx",
        "mean_net_sharpe_approx",
        "worst_max_drawdown_approx",
        "min_positive_period_rate",
        "negative_horizon_count",
        "selected_strategies",
    ]
    lines = [
        "# P60.2f PatchTST Guarded Policy Audit",
        "",
        "This audit does not retrain the model. It compares simple deployment policies using the P60.2e nonoverlap/10bps investment summary.",
        "",
        "Policies:",
        "- `research_all_long_short`: use long/short for all horizons; best for research spread, but P60.2e showed frozen h5/h30 failures.",
        "- `guarded_h5_h30_long_only`: use long-only for h5/h30 and long/short for h20.",
        "- `conservative_all_long_only`: use long-only for all horizons.",
        "",
        "## Policy Summary",
        "",
        markdown_table(summary.sort_values(["period_scope", "policy"]), summary_cols),
        "",
        "## Selected Horizon Rows",
        "",
        markdown_table(rows.sort_values(["period_scope", "policy", "horizon"]), focus_cols),
        "",
        "Interpretation:",
        "- A useful guard should keep full-window returns positive and reduce frozen-tail negative horizons.",
        "- This is a post-audit policy comparison, not a validation-selected deployment rule; it should guide the next locked validation experiment.",
        "",
    ]
    OUT_REPORT.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    focus = load_focus()
    rows = build_policy_rows(focus)
    summary = summarize_policy(rows)
    rows.to_csv(OUT_POLICY_ROWS, index=False, float_format="%.12g")
    summary.to_csv(OUT_POLICY_SUMMARY, index=False, float_format="%.12g")
    write_report(rows, summary)
    print(f"wrote {OUT_POLICY_ROWS}")
    print(f"wrote {OUT_POLICY_SUMMARY}")
    print(f"wrote {OUT_REPORT}")
    print(summary.sort_values(["period_scope", "policy"]).to_string(index=False))


if __name__ == "__main__":
    main()
