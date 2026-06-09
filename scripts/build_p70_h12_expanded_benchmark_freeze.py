#!/usr/bin/env python3
"""Freeze the expanded h12 benchmark after the P69 regime-selector audit.

This report is intentionally conservative: it records the stronger baselines
that P70 must beat before we can claim a real h12 improvement.
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Iterable


METRICS_DIR = Path("results/metrics")
PREFIX = "p69_expanded_h12_regime_selector"
OUT_PREFIX = "p70_h12_expanded_benchmark_freeze"

RANKIC_FILE = METRICS_DIR / f"{PREFIX}_rankic_summary.csv"
PORTFOLIO_FILE = METRICS_DIR / f"{PREFIX}_portfolio_summary.csv"
ROLLING_RANKIC_FILE = METRICS_DIR / f"{PREFIX}_rolling_rankic.csv"
ROLLING_PORTFOLIO_FILE = METRICS_DIR / f"{PREFIX}_rolling_portfolio.csv"

OUT_REPORT = METRICS_DIR / f"{OUT_PREFIX}_report.md"
OUT_LEADERBOARD = METRICS_DIR / f"{OUT_PREFIX}_leaderboard.csv"
OUT_DECISIONS = METRICS_DIR / f"{OUT_PREFIX}_decision_table.csv"

SCOPES = [
    "test_all",
    "post_lock_test",
    "post_lock_last120",
    "post_lock_last60",
    "post_lock_last20",
]

MODEL_LABELS = {
    "p63_dlinear_h12": "DLinear h12",
    "p63_kline_ridge_h12": "Ridge K-line h12",
    "p63_patchtst_tiny_seed2026": "PatchTST tiny seed2026",
    "p69_expanded_reversal_regime_selector": "P69 regime selector",
    "reversal_40": "Reversal 40",
    "reversal_5": "Reversal 5",
}


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        raise FileNotFoundError(path)
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def as_float(row: dict[str, str], key: str) -> float:
    value = row.get(key, "")
    if value == "":
        return float("nan")
    return float(value)


def fmt(value: float, digits: int = 6) -> str:
    if value != value:
        return "n/a"
    return f"{value:.{digits}f}"


def pct(value: float) -> str:
    if value != value:
        return "n/a"
    return f"{value * 100:.2f}%"


def label(model: str) -> str:
    return MODEL_LABELS.get(model, model)


def md_table(headers: list[str], rows: Iterable[Iterable[str]]) -> str:
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(str(x) for x in row) + " |")
    return "\n".join(lines)


def rankic_rows(rankic: list[dict[str, str]], scope: str) -> list[dict[str, str]]:
    rows = [r for r in rankic if r["scope"] == scope]
    rows.sort(key=lambda r: as_float(r, "mean_rank_ic"), reverse=True)
    return rows


def portfolio_rows(portfolio: list[dict[str, str]], scope: str, strategy: str) -> list[dict[str, str]]:
    rows = [r for r in portfolio if r["scope"] == scope and r["strategy"] == strategy]
    rows.sort(key=lambda r: as_float(r, "mean_net_return"), reverse=True)
    return rows


def best_row(rows: list[dict[str, str]], key: str) -> dict[str, str]:
    return max(rows, key=lambda r: as_float(r, key))


def build_leaderboard_csv(
    rankic: list[dict[str, str]],
    portfolio: list[dict[str, str]],
    rolling_rankic: list[dict[str, str]],
    rolling_portfolio: list[dict[str, str]],
) -> None:
    rows: list[dict[str, str]] = []
    for scope in SCOPES:
        for row in rankic_rows(rankic, scope):
            rows.append(
                {
                    "metric_type": "rankic",
                    "scope": scope,
                    "strategy": "",
                    "model": row["model"],
                    "model_label": label(row["model"]),
                    "windows": row["window_count"],
                    "value": row["mean_rank_ic"],
                    "positive_rate": row["positive_rank_ic_rate"],
                    "ir": row["rank_ic_ir"],
                    "turnover": "",
                }
            )
        for strategy in ["long_only_top20", "long_short_top_bottom20"]:
            for row in portfolio_rows(portfolio, scope, strategy):
                rows.append(
                    {
                        "metric_type": "portfolio_net",
                        "scope": scope,
                        "strategy": strategy,
                        "model": row["model"],
                        "model_label": label(row["model"]),
                        "windows": row["window_count"],
                        "value": row["mean_net_return"],
                        "positive_rate": row["positive_net_rate"],
                        "ir": row["net_ir"],
                        "turnover": row["mean_turnover"],
                    }
                )
    for row in rolling_rankic:
        if row["scope"] != "post_lock_test" or row["window_size"] not in {"20", "60"}:
            continue
        rows.append(
            {
                "metric_type": "rolling_rankic_min",
                "scope": row["scope"],
                "strategy": f"window{row['window_size']}",
                "model": row["model"],
                "model_label": label(row["model"]),
                "windows": row["rolling_block_count"],
                "value": row["min_rolling_rank_ic"],
                "positive_rate": row["positive_rolling_rate"],
                "ir": "",
                "turnover": "",
            }
        )
    for row in rolling_portfolio:
        if row["scope"] != "post_lock_test" or row["window_size"] not in {"20", "60"}:
            continue
        rows.append(
            {
                "metric_type": "rolling_portfolio_min_net",
                "scope": row["scope"],
                "strategy": f"{row['strategy']}_window{row['window_size']}",
                "model": row["model"],
                "model_label": label(row["model"]),
                "windows": row["rolling_block_count"],
                "value": row["min_rolling_net"],
                "positive_rate": row["positive_rolling_rate"],
                "ir": "",
                "turnover": "",
            }
        )

    with OUT_LEADERBOARD.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "metric_type",
                "scope",
                "strategy",
                "model",
                "model_label",
                "windows",
                "value",
                "positive_rate",
                "ir",
                "turnover",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)


def build_decisions(
    rankic: list[dict[str, str]],
    portfolio: list[dict[str, str]],
) -> list[dict[str, str]]:
    post_rankic = rankic_rows(rankic, "post_lock_test")
    post_lo = portfolio_rows(portfolio, "post_lock_test", "long_only_top20")
    post_ls = portfolio_rows(portfolio, "post_lock_test", "long_short_top_bottom20")
    last20_rankic = rankic_rows(rankic, "post_lock_last20")
    last20_lo = portfolio_rows(portfolio, "post_lock_last20", "long_only_top20")
    last20_ls = portfolio_rows(portfolio, "post_lock_last20", "long_short_top_bottom20")

    rankic_best = post_rankic[0]
    lo_best = post_lo[0]
    ls_best = post_ls[0]
    last20_best_rankic = last20_rankic[0]
    last20_best_lo = last20_lo[0]
    last20_best_ls = last20_ls[0]

    selector_post = next(r for r in post_rankic if r["model"] == "p69_expanded_reversal_regime_selector")
    selector_ls = next(r for r in post_ls if r["model"] == "p69_expanded_reversal_regime_selector")

    return [
        {
            "decision": "research_rankic_anchor",
            "choice": rankic_best["model"],
            "choice_label": label(rankic_best["model"]),
            "scope": "post_lock_test",
            "metric": "mean_rank_ic",
            "value": fmt(as_float(rankic_best, "mean_rank_ic")),
            "reason": "Strongest post-lock ranking baseline; P70 TSFM/residual work should beat it before claiming h12 improvement.",
        },
        {
            "decision": "long_only_anchor",
            "choice": lo_best["model"],
            "choice_label": label(lo_best["model"]),
            "scope": "post_lock_test",
            "metric": "mean_net_return",
            "value": fmt(as_float(lo_best, "mean_net_return")),
            "reason": "Best post-lock Top20 long-only net return; useful when short leg is unstable.",
        },
        {
            "decision": "long_short_anchor",
            "choice": ls_best["model"],
            "choice_label": label(ls_best["model"]),
            "scope": "post_lock_test",
            "metric": "mean_net_return",
            "value": fmt(as_float(ls_best, "mean_net_return")),
            "reason": "Best post-lock long-short net return; P70 must explain or improve short-leg behavior.",
        },
        {
            "decision": "p69_selector_status",
            "choice": selector_post["model"],
            "choice_label": label(selector_post["model"]),
            "scope": "post_lock_test",
            "metric": "rankic_and_long_short",
            "value": f"RankIC={fmt(as_float(selector_post, 'mean_rank_ic'))}; LS net={fmt(as_float(selector_ls, 'mean_net_return'))}",
            "reason": "Positive versus reversal_5, but below DLinear/Ridge/reversal_40/PatchTST on expanded post-lock benchmark; not the final h12 model.",
        },
        {
            "decision": "recent_last20_guard_required",
            "choice": "no_default_trade_without_guard",
            "choice_label": "No default h12 trade without guard",
            "scope": "post_lock_last20",
            "metric": "best_rankic_and_net",
            "value": (
                f"best RankIC={label(last20_best_rankic['model'])} "
                f"{fmt(as_float(last20_best_rankic, 'mean_rank_ic'))}; "
                f"best LO={label(last20_best_lo['model'])} "
                f"{fmt(as_float(last20_best_lo, 'mean_net_return'))}; "
                f"best LS={label(last20_best_ls['model'])} "
                f"{fmt(as_float(last20_best_ls, 'mean_net_return'))}"
            ),
            "reason": "All last20 RankIC and portfolio nets are negative, so P70 needs recent guard/no-trade logic.",
        },
    ]


def write_decision_csv(rows: list[dict[str, str]]) -> None:
    with OUT_DECISIONS.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["decision", "choice", "choice_label", "scope", "metric", "value", "reason"],
        )
        writer.writeheader()
        writer.writerows(rows)


def render_report(
    rankic: list[dict[str, str]],
    portfolio: list[dict[str, str]],
    rolling_rankic: list[dict[str, str]],
    rolling_portfolio: list[dict[str, str]],
    decisions: list[dict[str, str]],
) -> str:
    lines: list[str] = [
        "# P70 h12 Expanded Benchmark Freeze",
        "",
        "This report freezes the expanded h12 benchmark created from P69. It defines the baselines that the next P70 training or guard experiments must beat.",
        "",
        "## Decision Table",
        "",
        md_table(
            ["decision", "choice", "scope", "metric/value", "reason"],
            [
                [
                    d["decision"],
                    d["choice_label"],
                    d["scope"],
                    f"{d['metric']}={d['value']}",
                    d["reason"],
                ]
                for d in decisions
            ],
        ),
        "",
        "## RankIC Leaderboards",
    ]

    for scope in SCOPES:
        rows = rankic_rows(rankic, scope)
        lines.extend(
            [
                "",
                f"### {scope}",
                "",
                md_table(
                    ["rank", "model", "windows", "mean RankIC", "positive", "IR"],
                    [
                        [
                            str(i + 1),
                            label(r["model"]),
                            r["window_count"],
                            fmt(as_float(r, "mean_rank_ic")),
                            pct(as_float(r, "positive_rank_ic_rate")),
                            fmt(as_float(r, "rank_ic_ir")),
                        ]
                        for i, r in enumerate(rows)
                    ],
                ),
            ]
        )

    lines.append("")
    lines.append("## Portfolio Net Return")

    for scope in ["test_all", "post_lock_test", "post_lock_last120", "post_lock_last60", "post_lock_last20"]:
        for strategy in ["long_only_top20", "long_short_top_bottom20"]:
            rows = portfolio_rows(portfolio, scope, strategy)
            lines.extend(
                [
                    "",
                    f"### {scope} / {strategy}",
                    "",
                    md_table(
                        ["rank", "model", "windows", "mean net", "positive", "IR", "turnover"],
                        [
                            [
                                str(i + 1),
                                label(r["model"]),
                                r["window_count"],
                                fmt(as_float(r, "mean_net_return")),
                                pct(as_float(r, "positive_net_rate")),
                                fmt(as_float(r, "net_ir")),
                                fmt(as_float(r, "mean_turnover")),
                            ]
                            for i, r in enumerate(rows)
                        ],
                    ),
                ]
            )

    lines.extend(["", "## Rolling Post-Lock Stability", ""])
    rr_rows = [
        r
        for r in rolling_rankic
        if r["scope"] == "post_lock_test" and r["window_size"] in {"20", "60"}
    ]
    rr_rows.sort(key=lambda r: (int(r["window_size"]), -as_float(r, "min_rolling_rank_ic")))
    lines.append(
        md_table(
            ["window", "model", "blocks", "mean rolling RankIC", "min rolling RankIC", "positive"],
            [
                [
                    r["window_size"],
                    label(r["model"]),
                    r["rolling_block_count"],
                    fmt(as_float(r, "mean_rolling_rank_ic")),
                    fmt(as_float(r, "min_rolling_rank_ic")),
                    pct(as_float(r, "positive_rolling_rate")),
                ]
                for r in rr_rows
            ],
        )
    )

    lines.extend(["", "## Rolling Portfolio Stress", ""])
    rp_rows = [
        r
        for r in rolling_portfolio
        if r["scope"] == "post_lock_test" and r["window_size"] in {"20", "60"}
    ]
    rp_rows.sort(
        key=lambda r: (int(r["window_size"]), r["strategy"], -as_float(r, "min_rolling_net"))
    )
    lines.append(
        md_table(
            ["window", "strategy", "model", "blocks", "mean rolling net", "min rolling net", "positive"],
            [
                [
                    r["window_size"],
                    r["strategy"],
                    label(r["model"]),
                    r["rolling_block_count"],
                    fmt(as_float(r, "mean_rolling_net")),
                    fmt(as_float(r, "min_rolling_net")),
                    pct(as_float(r, "positive_rolling_rate")),
                ]
                for r in rp_rows
            ],
        )
    )

    lines.extend(
        [
            "",
            "## P70 Optimization Target",
            "",
            "- Primary h12 ranking target: beat post-lock DLinear h12 RankIC=0.086123 and Ridge h12 RankIC=0.077450 without losing recent stability.",
            "- Investment target: beat post-lock Ridge long-short net=0.015781 or justify a long-only fallback versus reversal_40 long-only net=0.008775.",
            "- Guard target: last20 currently has no positive model, so P70 must include a recent-risk guard rather than forcing h12 trades.",
            "- Scientific status: P69 selector remains a useful regime feature, but not a final model after expansion.",
            "",
            f"Generated files: `{OUT_LEADERBOARD}`, `{OUT_DECISIONS}`.",
        ]
    )
    return "\n".join(lines) + "\n"


def main() -> None:
    rankic = read_csv(RANKIC_FILE)
    portfolio = read_csv(PORTFOLIO_FILE)
    rolling_rankic = read_csv(ROLLING_RANKIC_FILE)
    rolling_portfolio = read_csv(ROLLING_PORTFOLIO_FILE)

    build_leaderboard_csv(rankic, portfolio, rolling_rankic, rolling_portfolio)
    decisions = build_decisions(rankic, portfolio)
    write_decision_csv(decisions)
    OUT_REPORT.write_text(
        render_report(rankic, portfolio, rolling_rankic, rolling_portfolio, decisions),
        encoding="utf-8",
    )
    print(f"Wrote {OUT_REPORT}")
    print(f"Wrote {OUT_LEADERBOARD}")
    print(f"Wrote {OUT_DECISIONS}")


if __name__ == "__main__":
    main()
