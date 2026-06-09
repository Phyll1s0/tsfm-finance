from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from train_p66_reversal_residual_adapter import PROJECT_ROOT, fmt, rank_ic


SELECTOR_MODEL = "p69_expanded_reversal_regime_selector"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="P69 expanded h12 reversal-regime selector audit.")
    parser.add_argument(
        "--features",
        default=str(PROJECT_ROOT / "data" / "processed" / "p63_all_a_300_features_h12.csv"),
    )
    parser.add_argument(
        "--dlinear-directions",
        default=str(PROJECT_ROOT / "results" / "metrics" / "p63_dlinear_all_a_300_h12_ctx40_seed7_directions.csv"),
    )
    parser.add_argument(
        "--ridge-directions",
        default=str(PROJECT_ROOT / "results" / "metrics" / "p63_all_a_300_h12_kline_ridge_directions.csv"),
    )
    parser.add_argument(
        "--patchtst-directions",
        default=str(
            PROJECT_ROOT
            / "results"
            / "metrics"
            / "p63_patchtst_tiny_all_a_300_h12_ctx40_p10s5_dm16_l1_seed2026_directions.csv"
        ),
    )
    parser.add_argument("--corr-threshold", type=float, default=0.367708)
    parser.add_argument("--lock-origin-date", default="2025-06-26")
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--cost-bps", type=float, default=10.0)
    parser.add_argument("--horizon", type=int, default=12)
    parser.add_argument("--min-assets", type=int, default=250)
    parser.add_argument("--output-prefix", default="p69_expanded_h12_regime_selector")
    return parser.parse_args()


def corr_rank(left: pd.Series, right: pd.Series) -> float:
    if left.nunique(dropna=True) < 2 or right.nunique(dropna=True) < 2:
        return float("nan")
    return float(left.rank(method="average").corr(right.rank(method="average")))


def load_reversal_directions(path: Path) -> pd.DataFrame:
    cols = ["symbol", "date", "split", "log_close", "target_return_12"]
    frame = pd.read_csv(path, usecols=cols)
    frame["date"] = pd.to_datetime(frame["date"]).dt.strftime("%Y-%m-%d")
    frame = frame.sort_values(["symbol", "date"]).copy()
    for horizon in [5, 40]:
        frame[f"past_return_{horizon}"] = frame.groupby("symbol")["log_close"].diff(horizon)
    frame = frame.dropna(subset=["target_return_12", "past_return_5", "past_return_40"]).copy()
    rows: list[pd.DataFrame] = []
    for horizon in [5, 40]:
        part = frame[["split", "symbol", "date", "target_return_12", f"past_return_{horizon}"]].copy()
        part = part.rename(
            columns={
                "date": "target_end",
                "target_return_12": "true_return",
                f"past_return_{horizon}": "past_return",
            }
        )
        part["context_end"] = part["target_end"]
        part["model"] = f"reversal_{horizon}"
        part["pred_return"] = -part["past_return"]
        rows.append(part[["split", "symbol", "context_end", "target_end", "model", "true_return", "pred_return"]])
    return pd.concat(rows, ignore_index=True)


def load_model_directions(path: Path, model_name: str) -> pd.DataFrame:
    cols = ["split", "symbol", "origin_date", "model", "horizon", "true_return", "pred_score"]
    frame = pd.read_csv(path, usecols=cols)
    frame = frame[frame["horizon"] == 12].copy()
    frame["origin_date"] = pd.to_datetime(frame["origin_date"]).dt.strftime("%Y-%m-%d")
    frame["context_end"] = frame["origin_date"]
    frame["target_end"] = frame["origin_date"]
    frame["model"] = model_name
    frame = frame.rename(columns={"pred_score": "pred_return"})
    return frame[["split", "symbol", "context_end", "target_end", "model", "true_return", "pred_return"]].dropna(
        subset=["true_return", "pred_return"]
    )


def build_selector(reversal: pd.DataFrame, dlinear: pd.DataFrame, threshold: float, min_assets: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    short = reversal[reversal["model"] == "reversal_5"].rename(columns={"pred_return": "short_score"})
    long = reversal[reversal["model"] == "reversal_40"].rename(columns={"pred_return": "long_score"})
    dlin = dlinear.rename(columns={"pred_return": "dlinear_score"})
    merged = (
        short[["split", "symbol", "context_end", "target_end", "true_return", "short_score"]]
        .merge(long[["symbol", "target_end", "long_score"]], on=["symbol", "target_end"], how="inner")
        .merge(dlin[["symbol", "target_end", "dlinear_score"]], on=["symbol", "target_end"], how="inner")
    )
    stats_rows: list[dict[str, object]] = []
    selector_frames: list[pd.DataFrame] = []
    for date, group in merged.groupby("target_end", sort=True):
        group = group.drop_duplicates("symbol").copy()
        if len(group) < min_assets:
            continue
        corr = corr_rank(group["dlinear_score"], group["long_score"])
        use_short = bool(np.isfinite(corr) and corr <= threshold)
        group["model"] = SELECTOR_MODEL
        group["source_model"] = "reversal_5" if use_short else "reversal_40"
        group["pred_return"] = np.where(use_short, group["short_score"], group["long_score"])
        selector_frames.append(
            group[["split", "symbol", "context_end", "target_end", "model", "source_model", "true_return", "pred_return"]]
        )
        stats_rows.append(
            {
                "target_end": date,
                "split": group["split"].iloc[0],
                "asset_count": int(len(group)),
                "dlinear_corr_long": corr,
                "source_model": "reversal_5" if use_short else "reversal_40",
            }
        )
    if not selector_frames:
        raise RuntimeError("No selector rows were built.")
    return pd.concat(selector_frames, ignore_index=True), pd.DataFrame(stats_rows)


def add_scopes(compare: pd.DataFrame, lock_origin_date: str) -> pd.DataFrame:
    test_dates = sorted(compare.loc[compare["split"] == "test", "target_end"].unique())
    post_lock = [date for date in test_dates if date > lock_origin_date]
    scopes: dict[str, set[str]] = {
        "test_all": set(test_dates),
        "pre_lock_test": {date for date in test_dates if date <= lock_origin_date},
        "post_lock_test": set(post_lock),
        "post_lock_first60": set(post_lock[:60]),
        "post_lock_last120": set(post_lock[-120:]),
        "post_lock_last60": set(post_lock[-60:]),
        "post_lock_last20": set(post_lock[-20:]),
    }
    frames: list[pd.DataFrame] = []
    for scope, dates in scopes.items():
        if not dates:
            continue
        part = compare[compare["target_end"].isin(dates)].copy()
        part["scope"] = scope
        frames.append(part)
    return pd.concat(frames, ignore_index=True)


def summarize_rankic(scoped: pd.DataFrame, min_assets: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows: list[dict[str, object]] = []
    for (scope, model, date), group in scoped.groupby(["scope", "model", "target_end"], sort=True):
        group = group.dropna(subset=["true_return", "pred_return"]).drop_duplicates("symbol")
        if len(group) < min_assets:
            continue
        rows.append(
            {
                "scope": scope,
                "model": model,
                "target_end": date,
                "asset_count": int(len(group)),
                "rank_ic": rank_ic(group),
                "directional_accuracy": float((np.sign(group["true_return"]) == np.sign(group["pred_return"])).mean()),
            }
        )
    by_window = pd.DataFrame(rows)
    if by_window.empty:
        return by_window, pd.DataFrame()

    def ir(values: pd.Series) -> float:
        clean = values.dropna()
        std = clean.std(ddof=1)
        if clean.empty or not np.isfinite(std) or std == 0:
            return float("nan")
        return float(clean.mean() / std)

    summary = (
        by_window.groupby(["scope", "model"], as_index=False)
        .agg(
            window_count=("rank_ic", "size"),
            mean_rank_ic=("rank_ic", "mean"),
            median_rank_ic=("rank_ic", "median"),
            positive_rank_ic_rate=("rank_ic", lambda x: float((x.dropna() > 0).mean()) if len(x.dropna()) else np.nan),
            rank_ic_ir=("rank_ic", ir),
            mean_directional_accuracy=("directional_accuracy", "mean"),
            mean_asset_count=("asset_count", "mean"),
        )
        .sort_values(["scope", "mean_rank_ic"], ascending=[True, False])
    )
    return by_window, summary


def portfolio_events(scoped: pd.DataFrame, top_k: int, cost_rate: float) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for (scope, model, date), group in scoped.groupby(["scope", "model", "target_end"], sort=True):
        group = group.dropna(subset=["true_return", "pred_return"]).drop_duplicates("symbol")
        if len(group) < top_k * 2:
            continue
        ordered = group.sort_values(["pred_return", "symbol"], ascending=[False, True])
        long = ordered.head(top_k)
        short = ordered.tail(top_k)
        rows.append(
            {
                "scope": scope,
                "model": model,
                "target_end": date,
                "long_symbols": "|".join(long["symbol"].astype(str)),
                "short_symbols": "|".join(short["symbol"].astype(str)),
                "long_gross_return": float(long["true_return"].mean()),
                "long_short_gross_spread": float(long["true_return"].mean() - short["true_return"].mean()),
            }
        )
    events = pd.DataFrame(rows)
    if events.empty:
        return events
    out: list[pd.DataFrame] = []
    for (scope, model), group in events.groupby(["scope", "model"], sort=True):
        group = group.sort_values("target_end").copy()
        prev_long: set[str] | None = None
        prev_short: set[str] | None = None
        long_turnover: list[float] = []
        short_turnover: list[float] = []
        for row in group.to_dict("records"):
            long_set = set(str(row["long_symbols"]).split("|"))
            short_set = set(str(row["short_symbols"]).split("|"))
            if prev_long is None:
                lt = 1.0
                st = 1.0
            else:
                lt = 1.0 - len(long_set & prev_long) / max(len(long_set), 1)
                st = 1.0 - len(short_set & prev_short) / max(len(short_set), 1)
            long_turnover.append(float(lt))
            short_turnover.append(float(st))
            prev_long = long_set
            prev_short = short_set
        group["long_turnover"] = long_turnover
        group["short_turnover"] = short_turnover
        group["long_only_net_return"] = group["long_gross_return"] - cost_rate * group["long_turnover"]
        group["long_short_net_return"] = group["long_short_gross_spread"] - cost_rate * (
            group["long_turnover"] + group["short_turnover"]
        )
        out.append(group)
    return pd.concat(out, ignore_index=True)


def ir(values: pd.Series) -> float:
    clean = values.dropna()
    std = clean.std(ddof=1)
    if clean.empty or not np.isfinite(std) or std == 0:
        return float("nan")
    return float(clean.mean() / std)


def summarize_portfolios(events: pd.DataFrame, horizon: int) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    annualizer = 252.0 / float(horizon)
    for (scope, model), group in events.groupby(["scope", "model"], sort=True):
        for strategy, net_col in [
            ("long_only_top20", "long_only_net_return"),
            ("long_short_top_bottom20", "long_short_net_return"),
        ]:
            rows.append(
                {
                    "scope": scope,
                    "model": model,
                    "strategy": strategy,
                    "window_count": int(len(group)),
                    "mean_net_return": float(group[net_col].mean()),
                    "median_net_return": float(group[net_col].median()),
                    "positive_net_rate": float((group[net_col] > 0).mean()),
                    "net_ir": ir(group[net_col]),
                    "annualized_approx": float(group[net_col].mean() * annualizer),
                    "mean_long_turnover": float(group["long_turnover"].mean()),
                    "mean_short_turnover": float(group["short_turnover"].mean()),
                    "mean_turnover": float(
                        group["long_turnover"].mean()
                        if strategy == "long_only_top20"
                        else (group["long_turnover"] + group["short_turnover"]).mean()
                    ),
                }
            )
    return pd.DataFrame(rows).sort_values(["scope", "strategy", "mean_net_return"], ascending=[True, True, False])


def rolling_audit(by_window: pd.DataFrame, events: pd.DataFrame, scope: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    rank_rows: list[dict[str, object]] = []
    scope_windows = by_window[by_window["scope"] == scope].copy()
    for model, group in scope_windows.groupby("model", sort=True):
        group = group.sort_values("target_end")
        for window in [20, 60]:
            if len(group) < window:
                continue
            vals = group["rank_ic"].rolling(window=window).mean().dropna()
            rank_rows.append(
                {
                    "scope": scope,
                    "model": model,
                    "window_size": int(window),
                    "rolling_block_count": int(len(vals)),
                    "mean_rolling_rank_ic": float(vals.mean()),
                    "min_rolling_rank_ic": float(vals.min()),
                    "positive_rolling_rate": float((vals > 0).mean()),
                }
            )
    port_rows: list[dict[str, object]] = []
    scope_events = events[events["scope"] == scope].copy()
    for model, group in scope_events.groupby("model", sort=True):
        group = group.sort_values("target_end")
        for strategy, col in [
            ("long_only_top20", "long_only_net_return"),
            ("long_short_top_bottom20", "long_short_net_return"),
        ]:
            for window in [20, 60]:
                if len(group) < window:
                    continue
                vals = group[col].rolling(window=window).mean().dropna()
                port_rows.append(
                    {
                        "scope": scope,
                        "model": model,
                        "strategy": strategy,
                        "window_size": int(window),
                        "rolling_block_count": int(len(vals)),
                        "mean_rolling_net": float(vals.mean()),
                        "min_rolling_net": float(vals.min()),
                        "positive_rolling_rate": float((vals > 0).mean()),
                    }
                )
    return pd.DataFrame(rank_rows), pd.DataFrame(port_rows)


def write_report(
    path: Path,
    args: argparse.Namespace,
    selector_stats: pd.DataFrame,
    rank_summary: pd.DataFrame,
    portfolio_summary: pd.DataFrame,
    rolling_rankic: pd.DataFrame,
    rolling_portfolio: pd.DataFrame,
) -> None:
    display_models = [SELECTOR_MODEL, "reversal_5", "reversal_40", "p63_dlinear_h12", "p63_kline_ridge_h12", "p63_patchtst_tiny_seed2026"]
    lines = [
        "# P69 Expanded h12 Regime Selector",
        "",
        "P69 applies the P68 locked rule to full daily h12 test windows after the lock date.",
        "",
        "Locked rule:",
        "",
        "```text",
        f"if rank_corr(DLinear_h12, reversal_40) <= {args.corr_threshold:.6f}:",
        "    use reversal_5",
        "else:",
        "    use reversal_40",
        "```",
        "",
        f"- lock origin date: `{args.lock_origin_date}`",
        f"- post-lock dates: {int((selector_stats['target_end'] > args.lock_origin_date).sum())}",
        "",
        "## Source Model Counts",
        "",
        "| scope | reversal_5 dates | reversal_40 dates |",
        "|---|---:|---:|",
    ]
    for scope in ["test_all", "pre_lock_test", "post_lock_test", "post_lock_last120", "post_lock_last60", "post_lock_last20"]:
        if scope == "test_all":
            dates = selector_stats
        elif scope == "pre_lock_test":
            dates = selector_stats[selector_stats["target_end"] <= args.lock_origin_date]
        elif scope == "post_lock_test":
            dates = selector_stats[selector_stats["target_end"] > args.lock_origin_date]
        else:
            post = selector_stats[selector_stats["target_end"] > args.lock_origin_date].sort_values("target_end")
            n = int(scope.rsplit("last", 1)[-1])
            dates = post.tail(n)
        counts = dates["source_model"].value_counts()
        lines.append(f"| {scope} | {int(counts.get('reversal_5', 0))} | {int(counts.get('reversal_40', 0))} |")

    lines.extend(
        [
            "",
            "## RankIC Summary",
            "",
            "| scope | model | windows | mean RankIC | positive rate | RankIC IR |",
            "|---|---|---:|---:|---:|---:|",
        ]
    )
    scope_order = {
        "test_all": 0,
        "pre_lock_test": 1,
        "post_lock_test": 2,
        "post_lock_first60": 3,
        "post_lock_last120": 4,
        "post_lock_last60": 5,
        "post_lock_last20": 6,
    }
    display_rank = rank_summary[rank_summary["model"].isin(display_models)].copy()
    display_rank["scope_order"] = display_rank["scope"].map(scope_order).fillna(99)
    for row in display_rank.sort_values(["scope_order", "mean_rank_ic"], ascending=[True, False]).to_dict("records"):
        lines.append(
            f"| {row['scope']} | {row['model']} | {int(row['window_count'])} | {fmt(row['mean_rank_ic'])} | "
            f"{float(row['positive_rank_ic_rate']):.2%} | {fmt(row['rank_ic_ir'])} |"
        )

    lines.extend(
        [
            "",
            "## Portfolio Summary",
            "",
            "| scope | strategy | model | windows | mean net | positive rate | net IR | turnover |",
            "|---|---|---|---:|---:|---:|---:|---:|",
        ]
    )
    display_port = portfolio_summary[portfolio_summary["model"].isin(display_models)].copy()
    display_port["scope_order"] = display_port["scope"].map(scope_order).fillna(99)
    for row in display_port.sort_values(["scope_order", "strategy", "mean_net_return"], ascending=[True, True, False]).to_dict("records"):
        lines.append(
            f"| {row['scope']} | {row['strategy']} | {row['model']} | {int(row['window_count'])} | "
            f"{fmt(row['mean_net_return'])} | {float(row['positive_net_rate']):.2%} | {fmt(row['net_ir'])} | {fmt(row['mean_turnover'])} |"
        )

    lines.extend(
        [
            "",
            "## Rolling Post-Lock Stability",
            "",
            "| model | window | mean rolling RankIC | min rolling RankIC | positive rate |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for row in rolling_rankic[rolling_rankic["model"].isin(display_models)].sort_values(["window_size", "mean_rolling_rank_ic"], ascending=[True, False]).to_dict("records"):
        lines.append(
            f"| {row['model']} | {int(row['window_size'])} | {fmt(row['mean_rolling_rank_ic'])} | "
            f"{fmt(row['min_rolling_rank_ic'])} | {float(row['positive_rolling_rate']):.2%} |"
        )

    lines.extend(
        [
            "",
            "## Rolling Post-Lock Portfolio",
            "",
            "| strategy | model | window | mean rolling net | min rolling net | positive rate |",
            "|---|---|---:|---:|---:|---:|",
        ]
    )
    for row in rolling_portfolio[rolling_portfolio["model"].isin(display_models)].sort_values(
        ["strategy", "window_size", "mean_rolling_net"], ascending=[True, True, False]
    ).to_dict("records"):
        lines.append(
            f"| {row['strategy']} | {row['model']} | {int(row['window_size'])} | {fmt(row['mean_rolling_net'])} | "
            f"{fmt(row['min_rolling_net'])} | {float(row['positive_rolling_rate']):.2%} |"
        )
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    reversal = load_reversal_directions(Path(args.features))
    dlinear = load_model_directions(Path(args.dlinear_directions), "p63_dlinear_h12")
    ridge = load_model_directions(Path(args.ridge_directions), "p63_kline_ridge_h12")
    patchtst = load_model_directions(Path(args.patchtst_directions), "p63_patchtst_tiny_seed2026")
    selector, selector_stats = build_selector(reversal, dlinear, args.corr_threshold, args.min_assets)
    compare = pd.concat(
        [
            reversal[reversal["model"].isin(["reversal_5", "reversal_40"])],
            dlinear,
            ridge,
            patchtst,
            selector.drop(columns=["source_model"]),
        ],
        ignore_index=True,
    )
    compare = compare[compare["split"] == "test"].copy()
    scoped = add_scopes(compare, args.lock_origin_date)
    rank_by_window, rank_summary = summarize_rankic(scoped, args.min_assets)
    events = portfolio_events(scoped, args.top_k, args.cost_bps / 10000.0)
    portfolio_summary = summarize_portfolios(events, args.horizon)
    rolling_rankic, rolling_portfolio = rolling_audit(rank_by_window, events, "post_lock_test")

    metrics_dir = PROJECT_ROOT / "results" / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    prefix = args.output_prefix
    paths = {
        "selector_directions": metrics_dir / f"{prefix}_directions.csv",
        "selector_stats": metrics_dir / f"{prefix}_selector_stats.csv",
        "rankic_by_window": metrics_dir / f"{prefix}_rankic_by_window.csv",
        "rankic_summary": metrics_dir / f"{prefix}_rankic_summary.csv",
        "portfolio_events": metrics_dir / f"{prefix}_portfolio_events.csv",
        "portfolio_summary": metrics_dir / f"{prefix}_portfolio_summary.csv",
        "rolling_rankic": metrics_dir / f"{prefix}_rolling_rankic.csv",
        "rolling_portfolio": metrics_dir / f"{prefix}_rolling_portfolio.csv",
        "report": metrics_dir / f"{prefix}_report.md",
    }
    selector.to_csv(paths["selector_directions"], index=False)
    selector_stats.to_csv(paths["selector_stats"], index=False)
    rank_by_window.to_csv(paths["rankic_by_window"], index=False)
    rank_summary.to_csv(paths["rankic_summary"], index=False)
    events.to_csv(paths["portfolio_events"], index=False)
    portfolio_summary.to_csv(paths["portfolio_summary"], index=False)
    rolling_rankic.to_csv(paths["rolling_rankic"], index=False)
    rolling_portfolio.to_csv(paths["rolling_portfolio"], index=False)
    write_report(paths["report"], args, selector_stats, rank_summary, portfolio_summary, rolling_rankic, rolling_portfolio)
    for path in paths.values():
        print(f"wrote {path}")
    display = rank_summary[
        (rank_summary["scope"].isin(["post_lock_test", "post_lock_last120", "post_lock_last60", "post_lock_last20"]))
        & (rank_summary["model"].isin([SELECTOR_MODEL, "reversal_5", "reversal_40", "p63_dlinear_h12"]))
    ]
    print(display.sort_values(["scope", "mean_rank_ic"], ascending=[True, False]).to_string(index=False))
    display_port = portfolio_summary[
        (portfolio_summary["scope"].isin(["post_lock_test", "post_lock_last120", "post_lock_last60", "post_lock_last20"]))
        & (portfolio_summary["model"].isin([SELECTOR_MODEL, "reversal_5", "reversal_40", "p63_dlinear_h12"]))
    ]
    print(display_port.sort_values(["scope", "strategy", "mean_net_return"], ascending=[True, True, False]).to_string(index=False))


if __name__ == "__main__":
    main()
