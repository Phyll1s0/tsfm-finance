from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from train_p66_reversal_residual_adapter import PROJECT_ROOT, fmt, load_directions, summarize


DEFAULT_COMPARE_MODELS = [
    "p68_validation_locked_reversal_regime_selector",
    "reversal_5",
    "reversal_40",
    "NeoQuasar/Kronos-small",
    "NeoQuasar/Kronos-base",
    "p63_kline_ridge_h12",
    "p63_dlinear_h12",
    "p63_patchtst_tiny_seed2026",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="P68 rolling/frozen and investment audit.")
    parser.add_argument(
        "--directions",
        default=str(
            PROJECT_ROOT
            / "results"
            / "metrics"
            / "p64_all_a_300_h12_n24_same_window_leaderboard_directions.csv"
        ),
    )
    parser.add_argument(
        "--selector-directions",
        default=str(PROJECT_ROOT / "results" / "metrics" / "p68_reversal_regime_selector_directions.csv"),
    )
    parser.add_argument("--model", action="append", default=[])
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--cost-bps", type=float, default=10.0)
    parser.add_argument("--horizon", type=int, default=12)
    parser.add_argument("--min-assets", type=int, default=250)
    parser.add_argument("--long-short-fraction", type=float, default=0.2)
    parser.add_argument("--output-prefix", default="p68_reversal_regime_selector_investment_audit")
    return parser.parse_args()


def load_selector(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path)
    frame["target_end"] = pd.to_datetime(frame["target_end"]).dt.strftime("%Y-%m-%d")
    frame["context_end"] = pd.to_datetime(frame["context_end"]).dt.strftime("%Y-%m-%d")
    frame["true_return"] = pd.to_numeric(frame["true_return"], errors="coerce")
    frame["pred_return"] = pd.to_numeric(frame["pred_return"], errors="coerce")
    return frame.dropna(subset=["symbol", "target_end", "model", "true_return", "pred_return"]).copy()


def build_compare(raw: pd.DataFrame, selector: pd.DataFrame, models: list[str]) -> pd.DataFrame:
    split_by_date = selector[["target_end", "split"]].drop_duplicates("target_end").set_index("target_end")["split"].to_dict()
    baseline_models = [model for model in models if model != "p68_validation_locked_reversal_regime_selector"]
    baselines = raw[raw["model"].isin(baseline_models) & raw["target_end"].isin(split_by_date)].copy()
    baselines["split"] = baselines["target_end"].map(split_by_date)
    return pd.concat([baselines, selector], ignore_index=True)


def scope_dates(compare: pd.DataFrame) -> dict[str, set[str]]:
    dates = sorted(compare["target_end"].unique())
    pretest = sorted(compare.loc[compare["split"] == "pretest", "target_end"].unique())
    test = sorted(compare.loc[compare["split"] == "test", "target_end"].unique())
    scopes: dict[str, set[str]] = {
        "all": set(dates),
        "pretest": set(pretest),
        "test": set(test),
    }
    if test:
        scopes["test_early5"] = set(test[:5])
        scopes["frozen_last5"] = set(test[-5:])
        scopes["frozen_last3"] = set(test[-3:])
    return scopes


def add_scopes(compare: pd.DataFrame) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    for scope, dates in scope_dates(compare).items():
        part = compare[compare["target_end"].isin(dates)].copy()
        part["split"] = scope
        frames.append(part)
    return pd.concat(frames, ignore_index=True)


def portfolio_events(
    compare: pd.DataFrame,
    top_k: int,
    cost_rate: float,
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    scoped = add_scopes(compare)
    for (scope, model, target_end), group in scoped.groupby(["split", "model", "target_end"], sort=True):
        group = group.dropna(subset=["true_return", "pred_return"]).drop_duplicates("symbol")
        if len(group) < max(top_k * 2, 2):
            continue
        ordered = group.sort_values(["pred_return", "symbol"], ascending=[False, True])
        long = ordered.head(top_k)
        short = ordered.tail(top_k)
        rows.append(
            {
                "scope": scope,
                "model": model,
                "target_end": target_end,
                "long_symbols": "|".join(long["symbol"].astype(str)),
                "short_symbols": "|".join(short["symbol"].astype(str)),
                "long_gross_return": float(long["true_return"].mean()),
                "short_gross_return": float(short["true_return"].mean()),
                "long_short_gross_spread": float(long["true_return"].mean() - short["true_return"].mean()),
                "long_positive_rate": float((long["true_return"] > 0).mean()),
                "short_positive_rate": float((short["true_return"] > 0).mean()),
                "asset_count": int(len(group)),
            }
        )
    events = pd.DataFrame(rows)
    if events.empty:
        return events

    cost_rows: list[pd.DataFrame] = []
    for (scope, model), group in events.groupby(["scope", "model"], sort=True):
        group = group.sort_values("target_end").copy()
        prev_long: set[str] | None = None
        prev_short: set[str] | None = None
        long_turnovers: list[float] = []
        short_turnovers: list[float] = []
        for row in group.to_dict("records"):
            long_set = set(str(row["long_symbols"]).split("|"))
            short_set = set(str(row["short_symbols"]).split("|"))
            if prev_long is None:
                long_turnover = 1.0
                short_turnover = 1.0
            else:
                long_turnover = 1.0 - len(long_set & prev_long) / max(len(long_set), 1)
                short_turnover = 1.0 - len(short_set & prev_short) / max(len(short_set), 1)
            long_turnovers.append(float(long_turnover))
            short_turnovers.append(float(short_turnover))
            prev_long = long_set
            prev_short = short_set
        group["long_turnover"] = long_turnovers
        group["short_turnover"] = short_turnovers
        group["long_only_net_return"] = group["long_gross_return"] - cost_rate * group["long_turnover"]
        group["long_short_net_return"] = group["long_short_gross_spread"] - cost_rate * (
            group["long_turnover"] + group["short_turnover"]
        )
        cost_rows.append(group)
    return pd.concat(cost_rows, ignore_index=True)


def max_drawdown(values: pd.Series) -> float:
    clean = values.dropna()
    if clean.empty:
        return float("nan")
    curve = clean.cumsum()
    drawdown = curve - curve.cummax()
    return float(drawdown.min())


def ir(values: pd.Series) -> float:
    clean = values.dropna()
    std = clean.std(ddof=1)
    if clean.empty or not np.isfinite(std) or std == 0:
        return float("nan")
    return float(clean.mean() / std)


def summarize_portfolios(events: pd.DataFrame, horizon: int) -> pd.DataFrame:
    if events.empty:
        return pd.DataFrame()
    rows: list[dict[str, object]] = []
    annualizer = 252.0 / float(horizon)
    for (scope, model), group in events.groupby(["scope", "model"], sort=True):
        for strategy, gross_col, net_col, turnover_col in [
            ("long_only_top20", "long_gross_return", "long_only_net_return", "long_turnover"),
            ("long_short_top_bottom20", "long_short_gross_spread", "long_short_net_return", None),
        ]:
            rows.append(
                {
                    "scope": scope,
                    "model": model,
                    "strategy": strategy,
                    "window_count": int(len(group)),
                    "mean_gross_return": float(group[gross_col].mean()),
                    "mean_net_return": float(group[net_col].mean()),
                    "median_net_return": float(group[net_col].median()),
                    "positive_net_rate": float((group[net_col] > 0).mean()),
                    "net_ir": ir(group[net_col]),
                    "annualized_approx": float(group[net_col].mean() * annualizer),
                    "max_drawdown_approx": max_drawdown(group[net_col]),
                    "mean_long_turnover": float(group["long_turnover"].mean()),
                    "mean_short_turnover": float(group["short_turnover"].mean()),
                    "mean_turnover": float(
                        group[turnover_col].mean()
                        if turnover_col is not None
                        else (group["long_turnover"] + group["short_turnover"]).mean()
                    ),
                }
            )
    return pd.DataFrame(rows).sort_values(["scope", "strategy", "mean_net_return"], ascending=[True, True, False])


def rolling_rankic_audit(by_window: pd.DataFrame, window_sizes: list[int]) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    all_rows = by_window[by_window["split"] == "all"].copy()
    for model, group in all_rows.groupby("model", sort=True):
        group = group.sort_values("target_end")
        for window in window_sizes:
            if len(group) < window:
                continue
            values = group["rank_ic"].rolling(window=window).mean()
            valid = values.dropna()
            rows.append(
                {
                    "model": model,
                    "window_size": int(window),
                    "rolling_block_count": int(len(valid)),
                    "mean_rolling_rank_ic": float(valid.mean()),
                    "min_rolling_rank_ic": float(valid.min()),
                    "max_rolling_rank_ic": float(valid.max()),
                    "positive_rolling_rate": float((valid > 0).mean()),
                }
            )
    return pd.DataFrame(rows).sort_values(["window_size", "mean_rolling_rank_ic"], ascending=[True, False])


def rolling_portfolio_audit(events: pd.DataFrame, window_sizes: list[int]) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    all_events = events[events["scope"] == "all"].copy()
    for model, group in all_events.groupby("model", sort=True):
        group = group.sort_values("target_end")
        for strategy, col in [
            ("long_only_top20", "long_only_net_return"),
            ("long_short_top_bottom20", "long_short_net_return"),
        ]:
            for window in window_sizes:
                if len(group) < window:
                    continue
                valid = group[col].rolling(window=window).mean().dropna()
                rows.append(
                    {
                        "model": model,
                        "strategy": strategy,
                        "window_size": int(window),
                        "rolling_block_count": int(len(valid)),
                        "mean_rolling_net": float(valid.mean()),
                        "min_rolling_net": float(valid.min()),
                        "max_rolling_net": float(valid.max()),
                        "positive_rolling_rate": float((valid > 0).mean()),
                    }
                )
    return pd.DataFrame(rows).sort_values(
        ["strategy", "window_size", "mean_rolling_net"], ascending=[True, True, False]
    )


def write_report(
    path: Path,
    args: argparse.Namespace,
    rankic_summary: pd.DataFrame,
    portfolio_summary: pd.DataFrame,
    rolling_rankic: pd.DataFrame,
    rolling_portfolio: pd.DataFrame,
) -> None:
    selector = "p68_validation_locked_reversal_regime_selector"
    lines = [
        "# P68 Rolling / Frozen / Investment Audit",
        "",
        "This audit checks whether the P68 regime selector remains useful beyond mean RankIC.",
        "",
        f"- top_k: {args.top_k}",
        f"- transaction cost: {args.cost_bps:g} bps per turnover unit",
        f"- horizon annualizer: 252 / {args.horizon}",
        "",
        "## RankIC By Scope",
        "",
        "| scope | model | windows | mean RankIC | positive rate | RankIC IR | long-short spread |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    display_models = [selector, "reversal_5", "reversal_40", "NeoQuasar/Kronos-small", "NeoQuasar/Kronos-base"]
    display_rankic = rankic_summary[rankic_summary["model"].isin(display_models)].copy()
    scope_order = {"all": 0, "pretest": 1, "test": 2, "test_early5": 3, "frozen_last5": 4, "frozen_last3": 5}
    display_rankic["scope_order"] = display_rankic["split"].map(scope_order).fillna(99)
    for row in display_rankic.sort_values(["scope_order", "mean_rank_ic"], ascending=[True, False]).to_dict("records"):
        lines.append(
            "| {scope} | {model} | {windows} | {rankic} | {pos} | {ir} | {spread} |".format(
                scope=row["split"],
                model=row["model"],
                windows=int(row["window_count"]),
                rankic=fmt(row["mean_rank_ic"]),
                pos=f"{float(row['positive_rank_ic_rate']):.2%}" if pd.notna(row["positive_rank_ic_rate"]) else "n/a",
                ir=fmt(row["rank_ic_ir"]),
                spread=fmt(row["mean_long_short_spread"]),
            )
        )

    lines.extend(
        [
            "",
            "## Net Portfolio Return By Scope",
            "",
            "| scope | strategy | model | windows | mean net | positive rate | net IR | annualized approx | max drawdown | turnover |",
            "|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    display_port = portfolio_summary[portfolio_summary["model"].isin(display_models)].copy()
    display_port["scope_order"] = display_port["scope"].map(scope_order).fillna(99)
    for row in display_port.sort_values(["scope_order", "strategy", "mean_net_return"], ascending=[True, True, False]).to_dict("records"):
        lines.append(
            "| {scope} | {strategy} | {model} | {windows} | {net} | {pos} | {ir} | {aer} | {dd} | {turnover} |".format(
                scope=row["scope"],
                strategy=row["strategy"],
                model=row["model"],
                windows=int(row["window_count"]),
                net=fmt(row["mean_net_return"]),
                pos=f"{float(row['positive_net_rate']):.2%}" if pd.notna(row["positive_net_rate"]) else "n/a",
                ir=fmt(row["net_ir"]),
                aer=fmt(row["annualized_approx"]),
                dd=fmt(row["max_drawdown_approx"]),
                turnover=fmt(row["mean_turnover"]),
            )
        )

    lines.extend(
        [
            "",
            "## Rolling Stability",
            "",
            "| model | window | rolling mean RankIC | min rolling RankIC | positive rolling rate |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for row in rolling_rankic[rolling_rankic["model"].isin(display_models)].to_dict("records"):
        lines.append(
            f"| {row['model']} | {int(row['window_size'])} | {fmt(row['mean_rolling_rank_ic'])} | "
            f"{fmt(row['min_rolling_rank_ic'])} | {float(row['positive_rolling_rate']):.2%} |"
        )

    lines.extend(
        [
            "",
            "## Rolling Portfolio Stability",
            "",
            "| strategy | model | window | rolling mean net | min rolling net | positive rolling rate |",
            "|---|---|---:|---:|---:|---:|",
        ]
    )
    display_roll_port = rolling_portfolio[rolling_portfolio["model"].isin(display_models)].copy()
    for row in display_roll_port.to_dict("records"):
        lines.append(
            f"| {row['strategy']} | {row['model']} | {int(row['window_size'])} | "
            f"{fmt(row['mean_rolling_net'])} | {fmt(row['min_rolling_net'])} | {float(row['positive_rolling_rate']):.2%} |"
        )

    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    raw = load_directions(Path(args.directions))
    selector = load_selector(Path(args.selector_directions))
    models = args.model or DEFAULT_COMPARE_MODELS
    compare = build_compare(raw, selector, models)
    scoped = add_scopes(compare)
    by_window, rankic_summary = summarize(scoped, args.long_short_fraction, args.min_assets)
    events = portfolio_events(compare, args.top_k, args.cost_bps / 10000.0)
    portfolio_summary = summarize_portfolios(events, args.horizon)
    rolling_rankic = rolling_rankic_audit(by_window, [3, 5])
    rolling_portfolio = rolling_portfolio_audit(events, [3, 5])

    metrics_dir = PROJECT_ROOT / "results" / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    prefix = args.output_prefix
    paths = {
        "rankic_by_window": metrics_dir / f"{prefix}_rankic_by_window.csv",
        "rankic_summary": metrics_dir / f"{prefix}_rankic_summary.csv",
        "portfolio_events": metrics_dir / f"{prefix}_portfolio_events.csv",
        "portfolio_summary": metrics_dir / f"{prefix}_portfolio_summary.csv",
        "rolling_rankic": metrics_dir / f"{prefix}_rolling_rankic.csv",
        "rolling_portfolio": metrics_dir / f"{prefix}_rolling_portfolio.csv",
        "report": metrics_dir / f"{prefix}_report.md",
    }
    by_window.to_csv(paths["rankic_by_window"], index=False)
    rankic_summary.to_csv(paths["rankic_summary"], index=False)
    events.to_csv(paths["portfolio_events"], index=False)
    portfolio_summary.to_csv(paths["portfolio_summary"], index=False)
    rolling_rankic.to_csv(paths["rolling_rankic"], index=False)
    rolling_portfolio.to_csv(paths["rolling_portfolio"], index=False)
    write_report(paths["report"], args, rankic_summary, portfolio_summary, rolling_rankic, rolling_portfolio)
    for path in paths.values():
        print(f"wrote {path}")
    selector_model = "p68_validation_locked_reversal_regime_selector"
    print(rankic_summary[rankic_summary["model"].isin([selector_model, "reversal_5", "reversal_40"])].to_string(index=False))
    print(portfolio_summary[portfolio_summary["model"].isin([selector_model, "reversal_5", "reversal_40"])].to_string(index=False))


if __name__ == "__main__":
    main()
