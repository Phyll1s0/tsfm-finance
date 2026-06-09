#!/usr/bin/env python3
"""Walk-forward recent guard audit for the expanded h12 benchmark.

The guard is deliberately simple and deployment-shaped:

1. Start from a long-short anchor model.
2. Look only at previous h12 event outcomes or RankIC values.
3. If recent performance is weak, switch to long-only or no-trade.
4. Select parameters on the first 120 post-lock dates, then audit later dates.
"""

from __future__ import annotations

import csv
import math
from dataclasses import dataclass
from pathlib import Path


METRICS_DIR = Path("results/metrics")
PREFIX = "p69_expanded_h12_regime_selector"
EVENTS_FILE = METRICS_DIR / f"{PREFIX}_portfolio_events.csv"
RANKIC_FILE = METRICS_DIR / f"{PREFIX}_rankic_by_window.csv"

OUT_PREFIX = "p70_recent_guard_audit"
OUT_REPORT = METRICS_DIR / f"{OUT_PREFIX}_report.md"
OUT_SUMMARY = METRICS_DIR / f"{OUT_PREFIX}_summary.csv"
OUT_EVENTS = METRICS_DIR / f"{OUT_PREFIX}_selected_events.csv"

SCOPE = "post_lock_test"
DEV_N = 120

BASE_MODELS = [
    "p63_kline_ridge_h12",
    "p63_dlinear_h12",
    "reversal_40",
    "p63_patchtst_tiny_seed2026",
    "p69_expanded_reversal_regime_selector",
]

MODEL_LABELS = {
    "p63_dlinear_h12": "DLinear h12",
    "p63_kline_ridge_h12": "Ridge K-line h12",
    "p63_patchtst_tiny_seed2026": "PatchTST tiny seed2026",
    "p69_expanded_reversal_regime_selector": "P69 regime selector",
    "reversal_40": "Reversal 40",
    "reversal_5": "Reversal 5",
}


@dataclass(frozen=True)
class Policy:
    name: str
    base_model: str
    signal: str
    lookback: int
    threshold: float
    fallback: str


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        raise FileNotFoundError(path)
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def label(model: str) -> str:
    return MODEL_LABELS.get(model, model)


def to_float(value: str) -> float:
    return float(value) if value else float("nan")


def fmt(value: float, digits: int = 6) -> str:
    if value != value:
        return "n/a"
    return f"{value:.{digits}f}"


def pct(value: float) -> str:
    if value != value:
        return "n/a"
    return f"{value * 100:.2f}%"


def mean(values: list[float]) -> float:
    if not values:
        return float("nan")
    return sum(values) / len(values)


def std(values: list[float]) -> float:
    if len(values) < 2:
        return float("nan")
    m = mean(values)
    return math.sqrt(sum((x - m) ** 2 for x in values) / (len(values) - 1))


def ir(values: list[float]) -> float:
    s = std(values)
    if not s or s != s:
        return float("nan")
    return mean(values) / s


def max_drawdown(values: list[float]) -> float:
    cumulative = 0.0
    peak = 0.0
    worst = 0.0
    for value in values:
        cumulative += value
        peak = max(peak, cumulative)
        worst = min(worst, cumulative - peak)
    return worst


def min_rolling_mean(values: list[float], window: int) -> float:
    if len(values) < window:
        return float("nan")
    return min(mean(values[i - window : i]) for i in range(window, len(values) + 1))


def md_table(headers: list[str], rows: list[list[str]]) -> str:
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def load_series() -> tuple[list[str], dict[tuple[str, str], dict[str, float]]]:
    events = read_csv(EVENTS_FILE)
    rankic = read_csv(RANKIC_FILE)
    event_map: dict[tuple[str, str], dict[str, float]] = {}
    dates = sorted(
        {
            row["target_end"]
            for row in events
            if row["scope"] == SCOPE and row["model"] in BASE_MODELS
        }
    )
    for row in events:
        if row["scope"] != SCOPE or row["model"] not in BASE_MODELS:
            continue
        key = (row["model"], row["target_end"])
        event_map[key] = {
            "long_only": to_float(row["long_only_net_return"]),
            "long_short": to_float(row["long_short_net_return"]),
        }
    for row in rankic:
        if row["scope"] != SCOPE or row["model"] not in BASE_MODELS:
            continue
        event_map.setdefault((row["model"], row["target_end"]), {})["rank_ic"] = to_float(
            row["rank_ic"]
        )
    return dates, event_map


def fallback_return(
    date: str,
    base_model: str,
    fallback: str,
    event_map: dict[tuple[str, str], dict[str, float]],
) -> tuple[float, str]:
    if fallback == "same_long_only":
        return event_map[(base_model, date)]["long_only"], "same_long_only"
    if fallback == "reversal40_long_only":
        return event_map[("reversal_40", date)]["long_only"], "reversal40_long_only"
    if fallback == "no_trade":
        return 0.0, "no_trade"
    raise ValueError(f"unknown fallback: {fallback}")


def apply_policy(
    policy: Policy,
    dates: list[str],
    event_map: dict[tuple[str, str], dict[str, float]],
) -> list[dict[str, str]]:
    events: list[dict[str, str]] = []
    for idx, date in enumerate(dates):
        base = event_map[(policy.base_model, date)]
        base_ls = base["long_short"]
        base_lo = base["long_only"]
        if policy.signal == "always_base" or idx < policy.lookback:
            guarded_return = base_ls
            action = "base_long_short"
            trigger_value = float("nan")
            guard_triggered = False
        else:
            hist_dates = dates[idx - policy.lookback : idx]
            if policy.signal == "ls_mean":
                hist = [event_map[(policy.base_model, d)]["long_short"] for d in hist_dates]
            elif policy.signal == "rankic_mean":
                hist = [event_map[(policy.base_model, d)]["rank_ic"] for d in hist_dates]
            else:
                raise ValueError(f"unknown signal: {policy.signal}")
            trigger_value = mean(hist)
            guard_triggered = trigger_value <= policy.threshold
            if guard_triggered:
                guarded_return, action = fallback_return(date, policy.base_model, policy.fallback, event_map)
            else:
                guarded_return = base_ls
                action = "base_long_short"
        events.append(
            {
                "policy": policy.name,
                "target_end": date,
                "base_model": policy.base_model,
                "base_model_label": label(policy.base_model),
                "signal": policy.signal,
                "lookback": str(policy.lookback),
                "threshold": fmt(policy.threshold),
                "fallback": policy.fallback,
                "action": action,
                "guard_triggered": str(int(guard_triggered)),
                "trigger_value": fmt(trigger_value),
                "base_long_short_net": fmt(base_ls),
                "base_long_only_net": fmt(base_lo),
                "guarded_net": fmt(guarded_return),
            }
        )
    return events


def summarize_events(events: list[dict[str, str]], scope: str, start: int, end: int | None) -> dict[str, str]:
    sliced = events[start:end]
    values = [to_float(row["guarded_net"]) for row in sliced]
    guard_rate = mean([float(row["guard_triggered"]) for row in sliced])
    return {
        "policy": events[0]["policy"],
        "scope": scope,
        "window_count": str(len(values)),
        "mean_net": fmt(mean(values)),
        "positive_rate": fmt(mean([1.0 if x > 0 else 0.0 for x in values])),
        "net_ir": fmt(ir(values)),
        "max_drawdown": fmt(max_drawdown(values)),
        "min_rolling20_mean": fmt(min_rolling_mean(values, 20)),
        "guard_rate": fmt(guard_rate),
    }


def summarize_policy(events: list[dict[str, str]]) -> list[dict[str, str]]:
    n = len(events)
    scopes = [
        ("post_lock_all", 0, None),
        ("dev_first120", 0, min(DEV_N, n)),
        ("eval_after120", min(DEV_N, n), None),
        ("eval_last60", max(n - 60, 0), None),
        ("eval_last20", max(n - 20, 0), None),
    ]
    return [summarize_events(events, name, start, end) for name, start, end in scopes]


def policy_grid() -> list[Policy]:
    policies: list[Policy] = []
    for base_model in BASE_MODELS:
        policies.append(
            Policy(
                name=f"{base_model}__always_long_short",
                base_model=base_model,
                signal="always_base",
                lookback=0,
                threshold=0.0,
                fallback="none",
            )
        )
        for signal in ["ls_mean", "rankic_mean"]:
            thresholds = [-0.01, -0.005, 0.0, 0.005, 0.01, 0.02]
            if signal == "rankic_mean":
                thresholds = [-0.02, 0.0, 0.02, 0.04, 0.06]
            for lookback in [10, 20, 40, 60]:
                for threshold in thresholds:
                    for fallback in ["same_long_only", "reversal40_long_only", "no_trade"]:
                        policies.append(
                            Policy(
                                name=(
                                    f"{base_model}__{signal}_lb{lookback}_le"
                                    f"{threshold:g}__{fallback}"
                                ),
                                base_model=base_model,
                                signal=signal,
                                lookback=lookback,
                                threshold=threshold,
                                fallback=fallback,
                            )
                        )
    return policies


def write_csv(path: Path, rows: list[dict[str, str]]) -> None:
    if not rows:
        raise ValueError(f"no rows for {path}")
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def select_policies(summary_rows: list[dict[str, str]]) -> list[tuple[str, str]]:
    by_policy: dict[str, dict[str, dict[str, str]]] = {}
    for row in summary_rows:
        by_policy.setdefault(row["policy"], {})[row["scope"]] = row

    def score(policy: str, scope: str, key: str) -> float:
        return to_float(by_policy[policy][scope][key])

    policies = list(by_policy)
    fixed_ridge = "p63_kline_ridge_h12__always_long_short"
    fixed_dlinear = "p63_dlinear_h12__always_long_short"
    fixed_reversal40 = "reversal_40__always_long_short"
    best_dev_mean = max(policies, key=lambda p: score(p, "dev_first120", "mean_net"))
    guarded = [p for p in policies if "__always_long_short" not in p]
    best_guarded_dev_mean = max(guarded, key=lambda p: score(p, "dev_first120", "mean_net"))
    best_guarded_dev_drawdown = max(
        guarded,
        key=lambda p: (
            score(p, "dev_first120", "mean_net")
            + 0.5 * score(p, "dev_first120", "min_rolling20_mean")
            + 0.1 * score(p, "dev_first120", "positive_rate")
        ),
    )
    best_eval_last20_oracle = max(policies, key=lambda p: score(p, "eval_last20", "mean_net"))

    ordered = [
        (fixed_ridge, "fixed Ridge long-short anchor"),
        (fixed_dlinear, "fixed DLinear long-short anchor"),
        (fixed_reversal40, "fixed reversal40 long-short anchor"),
        (best_dev_mean, "best first120 mean net"),
        (best_guarded_dev_mean, "best guarded first120 mean net"),
        (best_guarded_dev_drawdown, "best guarded first120 stability score"),
        (best_eval_last20_oracle, "last20 oracle, diagnostic only"),
    ]
    seen: set[str] = set()
    selected: list[tuple[str, str]] = []
    for policy, reason in ordered:
        if policy not in seen:
            selected.append((policy, reason))
            seen.add(policy)
    return selected


def render_report(summary_rows: list[dict[str, str]], selected: list[tuple[str, str]]) -> str:
    by_policy: dict[str, dict[str, dict[str, str]]] = {}
    for row in summary_rows:
        by_policy.setdefault(row["policy"], {})[row["scope"]] = row

    lines = [
        "# P70 Recent Guard Audit",
        "",
        "This audit tests simple walk-forward h12 guards using only previous post-lock outcomes.",
        "",
        "- Parameter selection window: first 120 post-lock dates.",
        "- Evaluation windows: dates after 120, last60, last20.",
        "- Guard actions: keep long-short, switch to long-only, switch to reversal40 long-only, or no-trade.",
        "",
        "## Selected Policies",
        "",
    ]

    rows: list[list[str]] = []
    selected_names = [policy for policy, _ in selected]
    reason_by_policy = {policy: reason for policy, reason in selected}
    for policy in selected_names:
        dev = by_policy[policy]["dev_first120"]
        after = by_policy[policy]["eval_after120"]
        last60 = by_policy[policy]["eval_last60"]
        last20 = by_policy[policy]["eval_last20"]
        rows.append(
            [
                reason_by_policy[policy],
                policy,
                dev["mean_net"],
                dev["min_rolling20_mean"],
                after["mean_net"],
                last60["mean_net"],
                last20["mean_net"],
                after["guard_rate"],
            ]
        )
    lines.append(
        md_table(
            [
                "selection",
                "policy",
                "dev mean",
                "dev min roll20",
                "after120 mean",
                "last60 mean",
                "last20 mean",
                "after120 guard rate",
            ],
            rows,
        )
    )

    lines.extend(["", "## Scope Details", ""])
    detail_rows: list[list[str]] = []
    for policy in selected_names:
        for scope in ["post_lock_all", "dev_first120", "eval_after120", "eval_last60", "eval_last20"]:
            row = by_policy[policy][scope]
            detail_rows.append(
                [
                    policy,
                    scope,
                    row["window_count"],
                    row["mean_net"],
                    pct(to_float(row["positive_rate"])),
                    row["net_ir"],
                    row["max_drawdown"],
                    row["min_rolling20_mean"],
                    row["guard_rate"],
                ]
            )
    lines.append(
        md_table(
            [
                "policy",
                "scope",
                "n",
                "mean net",
                "positive",
                "IR",
                "max DD",
                "min roll20",
                "guard rate",
            ],
            detail_rows,
        )
    )

    by_name = {p: by_policy[p] for p in selected_names}
    ridge_last20 = to_float(by_name["p63_kline_ridge_h12__always_long_short"]["eval_last20"]["mean_net"])
    best_locked = max(
        [
            p
            for p in selected_names
            if p != "p63_kline_ridge_h12__always_long_short"
            and "oracle" not in reason_by_policy[p]
        ],
        key=lambda p: to_float(by_policy[p]["eval_after120"]["mean_net"]),
    )
    best_last20_selected = max(
        selected_names, key=lambda p: to_float(by_policy[p]["eval_last20"]["mean_net"])
    )
    best_last20_locked = max(
        [p for p in selected_names if "oracle" not in reason_by_policy[p]],
        key=lambda p: to_float(by_policy[p]["eval_last20"]["mean_net"]),
    )
    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            f"- Fixed Ridge long-short last20 mean net is {fmt(ridge_last20)}.",
            f"- Among selected deployment-shaped policies, best after120 mean is `{best_locked}` with {by_policy[best_locked]['eval_after120']['mean_net']}.",
            f"- Best selected last20 mean is `{best_last20_selected}` with {by_policy[best_last20_selected]['eval_last20']['mean_net']}.",
            f"- Best non-oracle selected last20 mean is `{best_last20_locked}` with {by_policy[best_last20_locked]['eval_last20']['mean_net']}.",
            "- The row marked last20 oracle is diagnostic only and must not be described as a deployable locked policy.",
            "- If validation-selected guards improve after120 but fail last20, P70.2 should be recorded as a partial guard result and P70.3 should move to training-level fine-tune.",
            "",
            f"Generated files: `{OUT_SUMMARY}`, `{OUT_EVENTS}`.",
        ]
    )
    return "\n".join(lines) + "\n"


def main() -> None:
    dates, event_map = load_series()
    if len(dates) <= DEV_N:
        raise ValueError(f"need more than {DEV_N} dates, got {len(dates)}")

    all_summary: list[dict[str, str]] = []
    selected_events: list[dict[str, str]] = []
    events_by_policy: dict[str, list[dict[str, str]]] = {}
    for policy in policy_grid():
        events = apply_policy(policy, dates, event_map)
        events_by_policy[policy.name] = events
        all_summary.extend(summarize_policy(events))

    selected_with_reason = select_policies(all_summary)
    selected = [policy for policy, _ in selected_with_reason]
    for policy in selected:
        selected_events.extend(events_by_policy[policy])

    write_csv(OUT_SUMMARY, all_summary)
    write_csv(OUT_EVENTS, selected_events)
    OUT_REPORT.write_text(render_report(all_summary, selected_with_reason), encoding="utf-8")
    print(f"Wrote {OUT_REPORT}")
    print(f"Wrote {OUT_SUMMARY}")
    print(f"Wrote {OUT_EVENTS}")


if __name__ == "__main__":
    main()
