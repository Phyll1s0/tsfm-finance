from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
METRICS = PROJECT_ROOT / "results" / "metrics"

EVENT_COSTS = METRICS / "p60_patchtst_investment_audit_event_costs.csv"
OUT_SELECTION = METRICS / "p60_patchtst_locked_validation_guard_selection.csv"
OUT_EVAL = METRICS / "p60_patchtst_locked_validation_guard_eval.csv"
OUT_REPORT = METRICS / "p60_patchtst_locked_validation_guard_report.md"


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


def max_drawdown(log_returns: pd.Series) -> float:
    values = pd.to_numeric(log_returns, errors="coerce").fillna(0.0).to_numpy(dtype=float)
    if len(values) == 0:
        return float("nan")
    wealth = np.exp(np.cumsum(values))
    running_max = np.maximum.accumulate(wealth)
    return float((wealth / running_max - 1.0).min())


def load_events() -> pd.DataFrame:
    frame = pd.read_csv(EVENT_COSTS)
    focus = frame[
        (frame["mode"].astype(str) == "nonoverlap")
        & (frame["cost_bps"].astype(float) == 10.0)
        & (frame["model_label"].astype(str) == "horizon_capacity_selector")
    ].copy()
    focus["origin_date"] = pd.to_datetime(focus["origin_date"], errors="coerce")
    focus["horizon"] = focus["horizon"].astype(int)
    focus["net_holding_return"] = pd.to_numeric(focus["net_holding_return"], errors="coerce")
    focus["net_daily_return_approx"] = pd.to_numeric(focus["net_daily_return_approx"], errors="coerce")
    focus["drawdown_log_return"] = pd.to_numeric(focus["drawdown_log_return"], errors="coerce")
    return focus.dropna(subset=["origin_date", "horizon", "strategy", "period", "net_holding_return"])


def summarize(events: pd.DataFrame, scope_label: str) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for (horizon, strategy), group in events.groupby(["horizon", "strategy"], sort=True):
        group = group.sort_values("origin_date")
        daily = group["net_daily_return_approx"]
        daily_mean = float(daily.mean())
        daily_std = float(daily.std(ddof=1))
        rows.append(
            {
                "scope": scope_label,
                "horizon": int(horizon),
                "strategy": strategy,
                "window_count": int(len(group)),
                "mean_net_holding_return": float(group["net_holding_return"].mean()),
                "annualized_net_return_approx": daily_mean * 252.0,
                "net_sharpe_approx": daily_mean / daily_std * np.sqrt(252.0)
                if daily_std and not pd.isna(daily_std)
                else np.nan,
                "max_drawdown_approx": max_drawdown(group["drawdown_log_return"]),
                "positive_period_rate": float((group["net_holding_return"] > 0).mean()),
            }
        )
    return pd.DataFrame(rows)


def select_on_dev(dev_summary: pd.DataFrame) -> pd.DataFrame:
    rows: list[pd.Series] = []
    for horizon, group in dev_summary.groupby("horizon", sort=True):
        ranked = group.sort_values(
            ["mean_net_holding_return", "positive_period_rate", "max_drawdown_approx"],
            ascending=[False, False, False],
        )
        selected = ranked.iloc[0].copy()
        selected["selected_on"] = "dev_test"
        rows.append(selected)
    return pd.DataFrame(rows)


def materialize_locked_eval(selection: pd.DataFrame, all_summary: pd.DataFrame, frozen_summary: pd.DataFrame) -> pd.DataFrame:
    rows: list[pd.Series] = []
    for _, choice in selection.iterrows():
        horizon = int(choice["horizon"])
        strategy = str(choice["strategy"])
        for scope, source in [("dev_selected", selection), ("all", all_summary), ("frozen_tail_120", frozen_summary)]:
            match = source[(source["horizon"].astype(int) == horizon) & (source["strategy"].astype(str) == strategy)]
            if match.empty:
                continue
            row = match.iloc[0].copy()
            row["locked_policy"] = "dev_selected_long_only_vs_long_short"
            row["locked_strategy"] = strategy
            row["eval_scope"] = scope
            rows.append(row)
    return pd.DataFrame(rows)


def write_report(selection: pd.DataFrame, locked_eval: pd.DataFrame) -> None:
    select_cols = [
        "horizon",
        "strategy",
        "mean_net_holding_return",
        "annualized_net_return_approx",
        "positive_period_rate",
        "max_drawdown_approx",
    ]
    eval_cols = [
        "eval_scope",
        "horizon",
        "locked_strategy",
        "window_count",
        "mean_net_holding_return",
        "annualized_net_return_approx",
        "net_sharpe_approx",
        "max_drawdown_approx",
        "positive_period_rate",
    ]
    frozen = locked_eval[locked_eval["eval_scope"].astype(str) == "frozen_tail_120"].copy()
    negative_count = int((frozen["mean_net_holding_return"] <= 0).sum()) if not frozen.empty else 0
    lines = [
        "# P60.2g Locked Validation Guard",
        "",
        "This experiment selects long-only vs long-short using only the non-frozen `dev_test` portion of P60.2e, then evaluates the locked choices on frozen_tail_120.",
        "",
        "## Dev-selected Choices",
        "",
        markdown_table(selection.sort_values("horizon"), select_cols),
        "",
        "## Locked Evaluation",
        "",
        markdown_table(locked_eval.sort_values(["eval_scope", "horizon"]), eval_cols),
        "",
        "## Interpretation",
        "",
        f"- Frozen negative horizon count: {negative_count}",
        "- If dev selection still chooses frozen-failing long/short horizons, then a simple early-window selector is not enough.",
        "- This is a stricter audit than P60.2f because the frozen strategy is not chosen using frozen results.",
        "",
    ]
    OUT_REPORT.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    events = load_events()
    dev_events = events[events["period"].astype(str) == "dev_test"].copy()
    frozen_events = events[events["period"].astype(str).str.startswith("frozen_tail")].copy()
    dev_summary = summarize(dev_events, "dev_test")
    all_summary = summarize(events, "all")
    frozen_summary = summarize(frozen_events, "frozen_tail_120")
    selection = select_on_dev(dev_summary)
    locked_eval = materialize_locked_eval(selection, all_summary, frozen_summary)
    selection.to_csv(OUT_SELECTION, index=False, float_format="%.12g")
    locked_eval.to_csv(OUT_EVAL, index=False, float_format="%.12g")
    write_report(selection, locked_eval)
    print(f"wrote {OUT_SELECTION}")
    print(f"wrote {OUT_EVAL}")
    print(f"wrote {OUT_REPORT}")
    print(locked_eval.sort_values(["eval_scope", "horizon"]).to_string(index=False))


if __name__ == "__main__":
    main()
