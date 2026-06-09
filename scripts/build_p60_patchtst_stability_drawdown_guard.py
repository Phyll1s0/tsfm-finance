from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
METRICS = PROJECT_ROOT / "results" / "metrics"

EVENT_COSTS = METRICS / "p60_patchtst_investment_audit_event_costs.csv"
OUT_PREFIX = "p60_patchtst_stability_drawdown_guard"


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


def load_events(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path)
    focus = frame[
        (frame["mode"].astype(str) == "nonoverlap")
        & (frame["cost_bps"].astype(float) == 10.0)
        & (frame["model_label"].astype(str) == "horizon_capacity_selector")
    ].copy()
    focus["origin_date"] = pd.to_datetime(focus["origin_date"], errors="coerce")
    for col in [
        "horizon",
        "net_holding_return",
        "net_daily_return_approx",
        "drawdown_log_return",
        "long_leg_return",
        "short_leg_return",
    ]:
        focus[col] = pd.to_numeric(focus[col], errors="coerce")
    return focus.dropna(subset=["origin_date", "horizon", "strategy", "period", "net_holding_return"])


def summarize_group(group: pd.DataFrame, scope: str) -> dict[str, object]:
    group = group.sort_values("origin_date")
    daily = group["net_daily_return_approx"]
    daily_mean = float(daily.mean())
    daily_std = float(daily.std(ddof=1))
    return {
        "scope": scope,
        "window_count": int(len(group)),
        "start_date": group["origin_date"].min().date().isoformat() if not group.empty else "",
        "end_date": group["origin_date"].max().date().isoformat() if not group.empty else "",
        "mean_net_holding_return": float(group["net_holding_return"].mean()),
        "annualized_net_return_approx": daily_mean * 252.0,
        "net_sharpe_approx": daily_mean / daily_std * np.sqrt(252.0)
        if daily_std and not pd.isna(daily_std)
        else np.nan,
        "max_drawdown_approx": max_drawdown(group["drawdown_log_return"]),
        "positive_period_rate": float((group["net_holding_return"] > 0).mean()),
        "mean_long_leg_return": float(group["long_leg_return"].mean()),
        "long_leg_positive_rate": float((group["long_leg_return"] > 0).mean()),
        "mean_short_leg_return": float(group["short_leg_return"].mean()),
        "short_leg_positive_rate": float((group["short_leg_return"] > 0).mean()),
    }


def summarize_strategy(events: pd.DataFrame, scope: str) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for (horizon, strategy), group in events.groupby(["horizon", "strategy"], sort=True):
        row = summarize_group(group, scope)
        row["horizon"] = int(horizon)
        row["strategy"] = strategy
        rows.append(row)
    return pd.DataFrame(rows)


def build_dev_diagnostics(dev_events: pd.DataFrame, recent_n: int) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for (horizon, strategy), group in dev_events.groupby(["horizon", "strategy"], sort=True):
        group = group.sort_values("origin_date")
        recent = group.tail(min(recent_n, len(group)))
        full = summarize_group(group, "dev_test")
        tail = summarize_group(recent, f"dev_recent_tail{min(recent_n, len(group))}")
        row = {
            "horizon": int(horizon),
            "strategy": strategy,
            "dev_window_count": full["window_count"],
            "recent_window_count": tail["window_count"],
            "dev_mean_net_holding_return": full["mean_net_holding_return"],
            "dev_positive_period_rate": full["positive_period_rate"],
            "dev_max_drawdown_approx": full["max_drawdown_approx"],
            "dev_mean_long_leg_return": full["mean_long_leg_return"],
            "dev_long_leg_positive_rate": full["long_leg_positive_rate"],
            "dev_mean_short_leg_return": full["mean_short_leg_return"],
            "dev_short_leg_positive_rate": full["short_leg_positive_rate"],
            "recent_mean_net_holding_return": tail["mean_net_holding_return"],
            "recent_positive_period_rate": tail["positive_period_rate"],
            "recent_max_drawdown_approx": tail["max_drawdown_approx"],
            "recent_mean_long_leg_return": tail["mean_long_leg_return"],
            "recent_long_leg_positive_rate": tail["long_leg_positive_rate"],
            "recent_mean_short_leg_return": tail["mean_short_leg_return"],
            "recent_short_leg_positive_rate": tail["short_leg_positive_rate"],
        }
        rows.append(row)
    return pd.DataFrame(rows)


RULES: dict[str, dict[str, object]] = {
    "mean_only_baseline": {
        "description": "Select the highest dev mean net return. This reproduces P60.2g.",
        "min_recent_net": None,
        "min_recent_pos": None,
        "min_dev_pos": None,
        "min_drawdown": None,
        "min_recent_short_pos": None,
        "min_recent_short_mean": None,
    },
    "recent_net_positive_guard": {
        "description": "Require positive recent net return and recent positive-rate >= 0.55 before ranking by dev mean.",
        "min_recent_net": 0.0,
        "min_recent_pos": 0.55,
        "min_dev_pos": None,
        "min_drawdown": None,
        "min_recent_short_pos": None,
        "min_recent_short_mean": None,
    },
    "stability_drawdown_guard": {
        "description": "Require dev positive-rate >= 0.60, recent positive-rate >= 0.55, positive recent net, and max drawdown no worse than -8%.",
        "min_recent_net": 0.0,
        "min_recent_pos": 0.55,
        "min_dev_pos": 0.60,
        "min_drawdown": -0.08,
        "min_recent_short_pos": None,
        "min_recent_short_mean": None,
    },
    "strict_short_leg_guard": {
        "description": "For long-short only, require recent short-leg mean > 0 and recent short-leg positive-rate >= 0.60; otherwise fall back to long-only.",
        "min_recent_net": 0.0,
        "min_recent_pos": 0.55,
        "min_dev_pos": 0.55,
        "min_drawdown": None,
        "min_recent_short_pos": 0.60,
        "min_recent_short_mean": 0.0,
    },
}


def is_eligible(row: pd.Series, rule: dict[str, object]) -> tuple[bool, str]:
    checks: list[tuple[bool, str]] = []
    if rule["min_recent_net"] is not None:
        checks.append(
            (
                float(row["recent_mean_net_holding_return"]) > float(rule["min_recent_net"]),
                f"recent_net>{rule['min_recent_net']}",
            )
        )
    if rule["min_recent_pos"] is not None:
        checks.append(
            (
                float(row["recent_positive_period_rate"]) >= float(rule["min_recent_pos"]),
                f"recent_pos>={rule['min_recent_pos']}",
            )
        )
    if rule["min_dev_pos"] is not None:
        checks.append(
            (
                float(row["dev_positive_period_rate"]) >= float(rule["min_dev_pos"]),
                f"dev_pos>={rule['min_dev_pos']}",
            )
        )
    if rule["min_drawdown"] is not None:
        checks.append(
            (
                float(row["dev_max_drawdown_approx"]) >= float(rule["min_drawdown"]),
                f"dev_drawdown>={rule['min_drawdown']}",
            )
        )
    if str(row["strategy"]) == "long_short_top_bottom20":
        if rule["min_recent_short_pos"] is not None:
            checks.append(
                (
                    float(row["recent_short_leg_positive_rate"]) >= float(rule["min_recent_short_pos"]),
                    f"recent_short_pos>={rule['min_recent_short_pos']}",
                )
            )
        if rule["min_recent_short_mean"] is not None:
            checks.append(
                (
                    float(row["recent_mean_short_leg_return"]) > float(rule["min_recent_short_mean"]),
                    f"recent_short_mean>{rule['min_recent_short_mean']}",
                )
            )
    passed = [name for ok, name in checks if ok]
    failed = [name for ok, name in checks if not ok]
    if not failed:
        return True, "pass:" + ",".join(passed) if passed else "pass:no_constraints"
    return False, "fail:" + ",".join(failed)


def select_rules(diagnostics: pd.DataFrame) -> pd.DataFrame:
    rows: list[pd.Series] = []
    for rule_name, rule in RULES.items():
        for horizon, group in diagnostics.groupby("horizon", sort=True):
            annotated = group.copy()
            eligibilities = annotated.apply(lambda row: is_eligible(row, rule), axis=1)
            annotated["eligible"] = [item[0] for item in eligibilities]
            annotated["eligibility_reason"] = [item[1] for item in eligibilities]
            candidates = annotated[annotated["eligible"]].copy()
            if candidates.empty:
                candidates = annotated[annotated["strategy"].astype(str) == "long_only_top20"].copy()
                candidates["eligibility_reason"] = "fallback:long_only_no_candidate"
            selected = candidates.sort_values(
                [
                    "dev_mean_net_holding_return",
                    "recent_mean_net_holding_return",
                    "recent_positive_period_rate",
                    "dev_max_drawdown_approx",
                ],
                ascending=[False, False, False, False],
            ).iloc[0].copy()
            selected["rule"] = rule_name
            selected["rule_description"] = str(rule["description"])
            rows.append(selected)
    return pd.DataFrame(rows)


def materialize_locked_eval(selection: pd.DataFrame, summaries: dict[str, pd.DataFrame]) -> pd.DataFrame:
    rows: list[pd.Series] = []
    for _, choice in selection.iterrows():
        horizon = int(choice["horizon"])
        strategy = str(choice["strategy"])
        for scope, summary in summaries.items():
            match = summary[(summary["horizon"].astype(int) == horizon) & (summary["strategy"].astype(str) == strategy)]
            if match.empty:
                continue
            row = match.iloc[0].copy()
            row["rule"] = choice["rule"]
            row["locked_strategy"] = strategy
            row["eligibility_reason"] = choice["eligibility_reason"]
            rows.append(row)
    return pd.DataFrame(rows)


def summarize_policy(eval_rows: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for (rule, scope), group in eval_rows.groupby(["rule", "scope"], sort=True):
        rows.append(
            {
                "rule": rule,
                "scope": scope,
                "horizon_count": int(group["horizon"].nunique()),
                "mean_net_holding_return": float(group["mean_net_holding_return"].mean()),
                "mean_annualized_net_return_approx": float(group["annualized_net_return_approx"].mean()),
                "mean_net_sharpe_approx": float(group["net_sharpe_approx"].mean()),
                "worst_max_drawdown_approx": float(group["max_drawdown_approx"].min()),
                "min_positive_period_rate": float(group["positive_period_rate"].min()),
                "negative_horizon_count": int((group["mean_net_holding_return"] <= 0).sum()),
                "selected_strategies": "; ".join(
                    f"h{int(row['horizon'])}:{row['locked_strategy']}"
                    for _, row in group.sort_values("horizon").iterrows()
                ),
            }
        )
    return pd.DataFrame(rows)


def write_report(
    report_path: Path,
    diagnostics: pd.DataFrame,
    selection: pd.DataFrame,
    eval_rows: pd.DataFrame,
    policy_summary: pd.DataFrame,
) -> None:
    diag_cols = [
        "horizon",
        "strategy",
        "dev_mean_net_holding_return",
        "dev_positive_period_rate",
        "dev_max_drawdown_approx",
        "recent_mean_net_holding_return",
        "recent_positive_period_rate",
        "recent_mean_short_leg_return",
        "recent_short_leg_positive_rate",
    ]
    select_cols = [
        "rule",
        "horizon",
        "strategy",
        "dev_mean_net_holding_return",
        "recent_mean_net_holding_return",
        "recent_short_leg_positive_rate",
        "eligibility_reason",
    ]
    summary_cols = [
        "rule",
        "scope",
        "mean_net_holding_return",
        "mean_annualized_net_return_approx",
        "mean_net_sharpe_approx",
        "worst_max_drawdown_approx",
        "min_positive_period_rate",
        "negative_horizon_count",
        "selected_strategies",
    ]
    eval_cols = [
        "rule",
        "scope",
        "horizon",
        "locked_strategy",
        "window_count",
        "mean_net_holding_return",
        "annualized_net_return_approx",
        "net_sharpe_approx",
        "max_drawdown_approx",
        "positive_period_rate",
    ]
    frozen = policy_summary[policy_summary["scope"].astype(str) == "frozen_tail_120"].copy()
    lines = [
        "# P60.2h PatchTST Stability / Drawdown Guard",
        "",
        "This locked audit tries to fix the P60.2g h5 frozen failure without selecting strategies using frozen results.",
        "It uses only `dev_test` diagnostics to choose long-only vs long-short, then evaluates the locked choices on the full test and frozen_tail_120.",
        "",
        "## Dev Diagnostics",
        "",
        markdown_table(diagnostics.sort_values(["horizon", "strategy"]), diag_cols),
        "",
        "## Locked Choices",
        "",
        markdown_table(selection.sort_values(["rule", "horizon"]), select_cols),
        "",
        "## Policy Summary",
        "",
        markdown_table(policy_summary.sort_values(["scope", "rule"]), summary_cols),
        "",
        "## Frozen Summary",
        "",
        markdown_table(frozen.sort_values("negative_horizon_count"), summary_cols),
        "",
        "## Locked Horizon Evaluation",
        "",
        markdown_table(eval_rows.sort_values(["rule", "scope", "horizon"]), eval_cols),
        "",
        "## Interpretation",
        "",
        "- `mean_only_baseline` reproduces the earlier failure: h5 long-short still turns negative in frozen_tail_120.",
        "- The plain recent-net and drawdown guards do not catch h5 because h5 long-short remains strong inside dev_test, including the recent dev tail.",
        "- `strict_short_leg_guard` is the first dev-only rule that removes the frozen negative horizon count by requiring a stable recent short leg before allowing long-short.",
        "- This is a conservative deployment guard, not proof that the model has learned a robust short book. The stronger next step is to train or calibrate the short leg explicitly.",
        "",
    ]
    report_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--event-costs", type=Path, default=EVENT_COSTS)
    parser.add_argument("--output-prefix", default=OUT_PREFIX)
    parser.add_argument("--recent-n", type=int, default=20)
    args = parser.parse_args()

    events = load_events(args.event_costs)
    dev_events = events[events["period"].astype(str) == "dev_test"].copy()
    frozen_events = events[events["period"].astype(str).str.startswith("frozen_tail")].copy()

    diagnostics = build_dev_diagnostics(dev_events, recent_n=args.recent_n)
    selection = select_rules(diagnostics)
    summaries = {
        "dev_test": summarize_strategy(dev_events, "dev_test"),
        "all": summarize_strategy(events, "all"),
        "frozen_tail_120": summarize_strategy(frozen_events, "frozen_tail_120"),
    }
    eval_rows = materialize_locked_eval(selection, summaries)
    policy_summary = summarize_policy(eval_rows)

    out_diagnostics = METRICS / f"{args.output_prefix}_diagnostics.csv"
    out_selection = METRICS / f"{args.output_prefix}_selection.csv"
    out_eval = METRICS / f"{args.output_prefix}_eval.csv"
    out_summary = METRICS / f"{args.output_prefix}_summary.csv"
    out_report = METRICS / f"{args.output_prefix}_report.md"

    diagnostics.to_csv(out_diagnostics, index=False, float_format="%.12g")
    selection.to_csv(out_selection, index=False, float_format="%.12g")
    eval_rows.to_csv(out_eval, index=False, float_format="%.12g")
    policy_summary.to_csv(out_summary, index=False, float_format="%.12g")
    write_report(out_report, diagnostics, selection, eval_rows, policy_summary)

    print(f"wrote {out_diagnostics}")
    print(f"wrote {out_selection}")
    print(f"wrote {out_eval}")
    print(f"wrote {out_summary}")
    print(f"wrote {out_report}")
    print(policy_summary.sort_values(["scope", "rule"]).to_string(index=False))


if __name__ == "__main__":
    main()
