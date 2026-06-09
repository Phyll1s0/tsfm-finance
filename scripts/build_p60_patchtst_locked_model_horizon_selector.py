from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
METRICS = PROJECT_ROOT / "results" / "metrics"

DEFAULT_SUMMARY = METRICS / "p60_patchtst_finetune_investment_audit_summary.csv"
DEFAULT_OUTPUT_PREFIX = "p60_patchtst_locked_model_horizon_selector"

CANDIDATE_MODELS = [
    "d16_tiny_rank_mean_ensemble",
    "dm32_rank_mean_ensemble",
    "date_rank_finetune_rank_mean_ensemble",
]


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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="P60.2m locked model/horizon investment selector using dev_test only."
    )
    parser.add_argument("--summary", type=Path, default=DEFAULT_SUMMARY)
    parser.add_argument("--output-prefix", default=DEFAULT_OUTPUT_PREFIX)
    parser.add_argument("--models", nargs="+", default=CANDIDATE_MODELS)
    return parser.parse_args()


def load_focus(path: Path, models: list[str]) -> pd.DataFrame:
    frame = pd.read_csv(path)
    focus = frame[
        (frame["mode"].astype(str) == "nonoverlap")
        & (frame["cost_bps"].astype(float) == 10.0)
        & (frame["model_label"].astype(str).isin(models))
        & (frame["period_scope"].astype(str).isin(["dev_test", "all", "frozen_tail_120"]))
    ].copy()
    numeric_cols = [
        "horizon",
        "window_count",
        "mean_turnover",
        "mean_net_holding_return",
        "annualized_net_return_approx",
        "net_sharpe_approx",
        "max_drawdown_approx",
        "positive_period_rate",
    ]
    for col in numeric_cols:
        focus[col] = pd.to_numeric(focus[col], errors="coerce")
    return focus.dropna(subset=["horizon", "model_label", "strategy", "period_scope"])


def eligible_guarded(row: pd.Series) -> tuple[bool, str]:
    checks: list[tuple[bool, str]] = [
        (float(row["mean_net_holding_return"]) > 0.0, "mean_net>0"),
        (float(row["positive_period_rate"]) >= 0.60, "positive_rate>=0.60"),
    ]
    if str(row["strategy"]) == "long_short_top_bottom20":
        checks.append((float(row["max_drawdown_approx"]) >= -0.08, "long_short_drawdown>=-0.08"))
    passed = [name for ok, name in checks if ok]
    failed = [name for ok, name in checks if not ok]
    if failed:
        return False, "fail:" + ",".join(failed)
    return True, "pass:" + ",".join(passed)


def select_policy(dev: pd.DataFrame, policy: str) -> pd.DataFrame:
    rows: list[pd.Series] = []
    for horizon, group in dev.groupby("horizon", sort=True):
        current = group.copy()
        if policy == "dev_mean_net_selector":
            ranked = current.sort_values(
                ["mean_net_holding_return", "positive_period_rate", "max_drawdown_approx"],
                ascending=[False, False, False],
            )
            selected = ranked.iloc[0].copy()
            selected["eligibility_reason"] = "selected:max_dev_mean_net"
        elif policy == "dev_sharpe_selector":
            ranked = current.sort_values(
                ["net_sharpe_approx", "mean_net_holding_return", "positive_period_rate"],
                ascending=[False, False, False],
            )
            selected = ranked.iloc[0].copy()
            selected["eligibility_reason"] = "selected:max_dev_sharpe"
        elif policy == "guarded_dev_selector":
            eligibility = current.apply(eligible_guarded, axis=1)
            current["eligible"] = [item[0] for item in eligibility]
            current["eligibility_reason"] = [item[1] for item in eligibility]
            candidates = current[current["eligible"]].copy()
            if candidates.empty:
                candidates = current.copy()
                candidates["eligibility_reason"] = "fallback:no_guarded_candidate"
            ranked = candidates.sort_values(
                ["mean_net_holding_return", "net_sharpe_approx", "positive_period_rate"],
                ascending=[False, False, False],
            )
            selected = ranked.iloc[0].copy()
        else:
            raise ValueError(f"unknown policy: {policy}")
        selected["policy"] = policy
        rows.append(selected)
    return pd.DataFrame(rows)


def materialize_eval(selection: pd.DataFrame, focus: pd.DataFrame) -> pd.DataFrame:
    rows: list[pd.Series] = []
    for _, choice in selection.iterrows():
        horizon = int(choice["horizon"])
        model_label = str(choice["model_label"])
        strategy = str(choice["strategy"])
        for scope in ["dev_test", "all", "frozen_tail_120"]:
            match = focus[
                (focus["period_scope"].astype(str) == scope)
                & (focus["horizon"].astype(int) == horizon)
                & (focus["model_label"].astype(str) == model_label)
                & (focus["strategy"].astype(str) == strategy)
            ]
            if match.empty:
                continue
            row = match.iloc[0].copy()
            row["policy"] = choice["policy"]
            row["locked_model"] = model_label
            row["locked_strategy"] = strategy
            row["eligibility_reason"] = choice["eligibility_reason"]
            rows.append(row)
    return pd.DataFrame(rows)


def summarize_policy(eval_rows: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for (policy, scope), group in eval_rows.groupby(["policy", "period_scope"], sort=True):
        rows.append(
            {
                "policy": policy,
                "period_scope": scope,
                "horizon_count": int(group["horizon"].nunique()),
                "mean_net_holding_return": float(group["mean_net_holding_return"].mean()),
                "mean_annualized_net_return_approx": float(group["annualized_net_return_approx"].mean()),
                "mean_net_sharpe_approx": float(group["net_sharpe_approx"].mean()),
                "worst_max_drawdown_approx": float(group["max_drawdown_approx"].min()),
                "min_positive_period_rate": float(group["positive_period_rate"].min()),
                "negative_horizon_count": int((group["mean_net_holding_return"] <= 0).sum()),
                "selected": "; ".join(
                    f"h{int(row['horizon'])}:{row['locked_model']}:{row['locked_strategy']}"
                    for _, row in group.sort_values("horizon").iterrows()
                ),
            }
        )
    return pd.DataFrame(rows)


def write_report(
    output: Path,
    dev_candidates: pd.DataFrame,
    selection: pd.DataFrame,
    eval_rows: pd.DataFrame,
    policy_summary: pd.DataFrame,
) -> None:
    candidate_cols = [
        "horizon",
        "model_label",
        "strategy",
        "mean_net_holding_return",
        "net_sharpe_approx",
        "max_drawdown_approx",
        "positive_period_rate",
    ]
    selection_cols = [
        "policy",
        "horizon",
        "model_label",
        "strategy",
        "mean_net_holding_return",
        "net_sharpe_approx",
        "max_drawdown_approx",
        "positive_period_rate",
        "eligibility_reason",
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
        "selected",
    ]
    eval_cols = [
        "policy",
        "period_scope",
        "horizon",
        "locked_model",
        "locked_strategy",
        "window_count",
        "mean_net_holding_return",
        "annualized_net_return_approx",
        "net_sharpe_approx",
        "max_drawdown_approx",
        "positive_period_rate",
    ]
    frozen = policy_summary[policy_summary["period_scope"].astype(str) == "frozen_tail_120"].copy()
    lines = [
        "# P60.2m Locked Model / Horizon Investment Selector",
        "",
        "This audit selects the PatchTST variant and portfolio strategy using only `dev_test`, then evaluates the locked choices on `all` and `frozen_tail_120`.",
        "",
        "Candidate models: d16 tiny ensemble, dm32 ensemble, and date-rank fine-tune ensemble.",
        "Candidate strategies: long-only top20 and long-short top/bottom20.",
        "",
        "## Dev Candidates",
        "",
        markdown_table(dev_candidates.sort_values(["horizon", "mean_net_holding_return"], ascending=[True, False]), candidate_cols),
        "",
        "## Locked Choices",
        "",
        markdown_table(selection.sort_values(["policy", "horizon"]), selection_cols),
        "",
        "## Policy Summary",
        "",
        markdown_table(policy_summary.sort_values(["period_scope", "policy"]), summary_cols),
        "",
        "## Frozen Summary",
        "",
        markdown_table(frozen.sort_values(["negative_horizon_count", "mean_net_holding_return"], ascending=[True, False]), summary_cols),
        "",
        "## Locked Horizon Evaluation",
        "",
        markdown_table(eval_rows.sort_values(["policy", "period_scope", "horizon"]), eval_cols),
        "",
        "## Interpretation",
        "",
        "- `dev_mean_net_selector` is the main deployment-style rule: it chooses the best mean net return on dev_test only.",
        "- `dev_sharpe_selector` checks whether risk-adjusted dev selection changes the locked choices.",
        "- `guarded_dev_selector` adds simple dev-only positivity and drawdown constraints before ranking by dev return.",
        "- A valid rule must be chosen without seeing frozen results; frozen_tail_120 is used only as an out-of-sample audit.",
        "",
    ]
    output.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    focus = load_focus(args.summary, args.models)
    dev = focus[focus["period_scope"].astype(str) == "dev_test"].copy()
    policies = ["dev_mean_net_selector", "dev_sharpe_selector", "guarded_dev_selector"]
    selection = pd.concat([select_policy(dev, policy) for policy in policies], ignore_index=True)
    eval_rows = materialize_eval(selection, focus)
    policy_summary = summarize_policy(eval_rows)

    metrics_dir = args.summary.parent
    out_selection = metrics_dir / f"{args.output_prefix}_selection.csv"
    out_eval = metrics_dir / f"{args.output_prefix}_eval.csv"
    out_summary = metrics_dir / f"{args.output_prefix}_summary.csv"
    out_report = metrics_dir / f"{args.output_prefix}_report.md"
    selection.to_csv(out_selection, index=False, float_format="%.12g")
    eval_rows.to_csv(out_eval, index=False, float_format="%.12g")
    policy_summary.to_csv(out_summary, index=False, float_format="%.12g")
    write_report(out_report, dev, selection, eval_rows, policy_summary)
    print(f"wrote {out_selection}")
    print(f"wrote {out_eval}")
    print(f"wrote {out_summary}")
    print(f"wrote {out_report}")
    print(policy_summary.sort_values(["period_scope", "policy"]).to_string(index=False))


if __name__ == "__main__":
    main()
