from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(PROJECT_ROOT / ".cache" / "matplotlib"))

import numpy as np
import pandas as pd

SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))
SCRIPT_ROOT = PROJECT_ROOT / "scripts"
if str(SCRIPT_ROOT) not in sys.path:
    sys.path.insert(0, str(SCRIPT_ROOT))

from summarize_rank_ic import summarize_by_model, summarize_rank_ic
from tsfm_finance.data.features import build_financial_features


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="P4 robustness audit: non-overlap RankIC, HAC/bootstrap inference, costs, drawdown, and purge audit."
    )
    parser.add_argument(
        "--directions",
        default=str(PROJECT_ROOT / "results" / "metrics" / "personal_watchlist_mid_horizon_regime_reranker_directions.csv"),
    )
    parser.add_argument(
        "--data",
        default=str(PROJECT_ROOT / "data" / "processed" / "yfinance_personal_watchlist_daily_ohlcv_latest.csv"),
    )
    parser.add_argument("--horizons", type=int, nargs="+", default=[10, 30, 90])
    parser.add_argument("--models", nargs="+", default=None)
    parser.add_argument("--train-end", default="2021-12-31")
    parser.add_argument("--val-end", default="2023-12-31")
    parser.add_argument("--min-assets", type=int, default=5)
    parser.add_argument("--long-short-fraction", type=float, default=0.2)
    parser.add_argument("--cost-bps", type=float, nargs="+", default=[0.0, 5.0, 10.0, 25.0])
    parser.add_argument("--bootstrap-samples", type=int, default=2000)
    parser.add_argument("--random-seed", type=int, default=20260529)
    parser.add_argument("--output-prefix", default=None)
    return parser.parse_args()


def resolve_output_prefix(directions_path: Path, explicit: str | None) -> str:
    if explicit:
        return explicit
    stem = directions_path.stem
    if stem.endswith("_directions"):
        stem = stem[: -len("_directions")]
    return f"{stem}_p4_robustness"


def safe_markdown_table(frame: pd.DataFrame) -> str:
    columns = list(frame.columns)
    lines = [
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join(["---"] * len(columns)) + " |",
    ]
    for _, row in frame.iterrows():
        values: list[str] = []
        for column in columns:
            value = row[column]
            if isinstance(value, float):
                values.append("" if np.isnan(value) else f"{value:.6g}")
            else:
                values.append(str(value))
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines)


def rank_ic(frame: pd.DataFrame) -> float:
    if frame["true_return"].nunique(dropna=True) < 2 or frame["pred_return"].nunique(dropna=True) < 2:
        return float("nan")
    true_rank = frame["true_return"].rank(method="average")
    pred_rank = frame["pred_return"].rank(method="average")
    return float(true_rank.corr(pred_rank, method="pearson"))


def information_ratio(values: pd.Series) -> float:
    clean = values.dropna()
    std = clean.std(ddof=1)
    if clean.empty or pd.isna(std) or std == 0:
        return float("nan")
    return float(clean.mean() / std)


def hac_t_stat(values: pd.Series, lag: int) -> tuple[float, float]:
    clean = pd.to_numeric(values, errors="coerce").dropna().to_numpy(dtype=float)
    n = len(clean)
    if n < 3:
        return float("nan"), float("nan")
    lag = min(max(int(lag), 0), n - 1)
    mean = float(clean.mean())
    demeaned = clean - mean
    gamma0 = float(np.dot(demeaned, demeaned) / n)
    long_run_var = gamma0
    for k in range(1, lag + 1):
        gamma = float(np.dot(demeaned[k:], demeaned[:-k]) / n)
        weight = 1.0 - k / (lag + 1.0)
        long_run_var += 2.0 * weight * gamma
    long_run_var = max(long_run_var, 0.0)
    se = float(np.sqrt(long_run_var / n))
    if se == 0:
        return float("nan"), float("nan")
    return float(mean / se), se


def moving_block_bootstrap_mean_ci(
    values: pd.Series,
    block_length: int,
    samples: int,
    rng: np.random.Generator,
) -> tuple[float, float]:
    clean = pd.to_numeric(values, errors="coerce").dropna().to_numpy(dtype=float)
    n = len(clean)
    if n == 0:
        return float("nan"), float("nan")
    block_length = min(max(int(block_length), 1), n)
    starts = np.arange(0, n - block_length + 1)
    if len(starts) == 0:
        return float("nan"), float("nan")
    means = np.empty(samples, dtype=float)
    blocks_needed = int(np.ceil(n / block_length))
    for idx in range(samples):
        sampled_starts = rng.choice(starts, size=blocks_needed, replace=True)
        boot = np.concatenate([clean[start : start + block_length] for start in sampled_starts])[:n]
        means[idx] = boot.mean()
    return float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def select_non_overlapping_dates(dates: pd.Series, horizon: int) -> set[pd.Timestamp]:
    unique_dates = pd.to_datetime(pd.Series(dates).dropna().unique())
    unique_dates = pd.Series(unique_dates).sort_values().reset_index(drop=True)
    if unique_dates.empty:
        return set()
    return set(unique_dates.iloc[:: max(1, int(horizon))].tolist())


def summarize_rankic_rows(rankic_rows: pd.DataFrame, rng: np.random.Generator, bootstrap_samples: int) -> pd.DataFrame:
    rows: list[dict] = []
    for (horizon, model), frame in rankic_rows.groupby(["horizon", "model"], sort=False):
        frame = frame.sort_values("group_value").copy()
        lag = max(0, int(horizon) - 1)
        rank_t, rank_se = hac_t_stat(frame["rank_ic"], lag=lag)
        spread_t, spread_se = hac_t_stat(frame["long_short_spread"], lag=lag)
        rank_lo, rank_hi = moving_block_bootstrap_mean_ci(frame["rank_ic"], int(horizon), bootstrap_samples, rng)
        spread_lo, spread_hi = moving_block_bootstrap_mean_ci(
            frame["long_short_spread"],
            int(horizon),
            bootstrap_samples,
            rng,
        )
        rows.append(
            {
                "horizon": int(horizon),
                "model": model,
                "window_count": len(frame),
                "mean_rank_ic": float(frame["rank_ic"].mean()),
                "rank_ic_ir": information_ratio(frame["rank_ic"]),
                "rank_ic_hac_t": rank_t,
                "rank_ic_hac_se": rank_se,
                "rank_ic_block_ci_low": rank_lo,
                "rank_ic_block_ci_high": rank_hi,
                "mean_long_short_spread": float(frame["long_short_spread"].mean()),
                "spread_hac_t": spread_t,
                "spread_hac_se": spread_se,
                "spread_block_ci_low": spread_lo,
                "spread_block_ci_high": spread_hi,
                "positive_rank_ic_rate": float((frame["rank_ic"].dropna() > 0).mean()),
                "mean_directional_accuracy": float(frame["directional_accuracy"].mean()),
            }
        )
    return pd.DataFrame(rows).sort_values(["horizon", "mean_rank_ic"], ascending=[True, False])


def build_position_frame(
    directions: pd.DataFrame,
    long_short_fraction: float,
    min_assets: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    portfolio_rows: list[dict] = []
    holding_rows: list[dict] = []
    data = directions.dropna(subset=["symbol", "model", "origin_date", "true_return", "pred_return"]).copy()
    for (horizon, model, origin_date), frame in data.groupby(["horizon", "model", "origin_date"], sort=False):
        frame = frame.drop_duplicates("symbol", keep="last")
        if len(frame) < min_assets or frame["pred_return"].nunique(dropna=True) < 2:
            continue
        side_count = max(1, int(np.floor(len(frame) * long_short_fraction)))
        ordered = frame.sort_values("pred_return", ascending=False)
        long = ordered.head(side_count).copy()
        short = ordered.tail(side_count).copy()
        long_weight = 1.0 / side_count
        short_weight = -1.0 / side_count
        long_return = float((long["true_return"] * long_weight).sum())
        short_return = float((short["true_return"] * (-short_weight)).sum())
        spread = long_return - short_return
        portfolio_rows.append(
            {
                "horizon": int(horizon),
                "model": model,
                "origin_date": pd.Timestamp(origin_date),
                "asset_count": len(frame),
                "side_count": side_count,
                "long_mean_return": long_return,
                "short_mean_return": short_return,
                "long_short_spread": spread,
                "gross_daily_return_approx": spread / int(horizon),
            }
        )
        for symbol, weight in zip(long["symbol"], np.full(len(long), long_weight)):
            holding_rows.append({"horizon": int(horizon), "model": model, "origin_date": pd.Timestamp(origin_date), "symbol": symbol, "weight": weight})
        for symbol, weight in zip(short["symbol"], np.full(len(short), short_weight)):
            holding_rows.append({"horizon": int(horizon), "model": model, "origin_date": pd.Timestamp(origin_date), "symbol": symbol, "weight": weight})
    return pd.DataFrame(portfolio_rows), pd.DataFrame(holding_rows)


def add_turnover(portfolio: pd.DataFrame, holdings: pd.DataFrame) -> pd.DataFrame:
    if portfolio.empty:
        return portfolio.assign(turnover=np.nan)
    rows: list[pd.DataFrame] = []
    for (horizon, model), port_group in portfolio.groupby(["horizon", "model"], sort=False):
        hold_group = holdings[(holdings["horizon"] == horizon) & (holdings["model"] == model)]
        dates = sorted(port_group["origin_date"].unique())
        previous: pd.Series | None = None
        turnovers: dict[pd.Timestamp, float] = {}
        for date in dates:
            current = hold_group[hold_group["origin_date"] == date].set_index("symbol")["weight"]
            if previous is None:
                turnovers[pd.Timestamp(date)] = float(current.abs().sum())
            else:
                aligned = pd.concat([previous.rename("prev"), current.rename("curr")], axis=1).fillna(0.0)
                turnovers[pd.Timestamp(date)] = float((aligned["curr"] - aligned["prev"]).abs().sum())
            previous = current
        out = port_group.copy()
        out["turnover"] = out["origin_date"].map(turnovers)
        rows.append(out)
    return pd.concat(rows, ignore_index=True)


def max_drawdown_from_log_returns(log_returns: pd.Series) -> float:
    clean = pd.to_numeric(log_returns, errors="coerce").fillna(0.0).to_numpy(dtype=float)
    if len(clean) == 0:
        return float("nan")
    wealth = np.exp(np.cumsum(clean))
    running_max = np.maximum.accumulate(wealth)
    drawdown = wealth / running_max - 1.0
    return float(drawdown.min())


def summarize_portfolio(
    portfolio: pd.DataFrame,
    cost_bps: list[float],
    amortize_cost_by_horizon: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if portfolio.empty:
        return pd.DataFrame(), pd.DataFrame()
    daily_rows: list[pd.DataFrame] = []
    summary_rows: list[dict] = []
    for cost in cost_bps:
        cost_rate = float(cost) / 10000.0
        cost_frame = portfolio.copy()
        cost_frame["cost_bps"] = float(cost)
        cost_frame["transaction_cost"] = cost_frame["turnover"].fillna(0.0) * cost_rate
        if amortize_cost_by_horizon:
            amortization_days = cost_frame["horizon"].astype(float)
        else:
            amortization_days = pd.Series(1.0, index=cost_frame.index)
        cost_frame["cost_amortization_days"] = amortization_days
        cost_frame["net_daily_return_approx"] = cost_frame["gross_daily_return_approx"] - (
            cost_frame["transaction_cost"] / amortization_days
        )
        daily_rows.append(cost_frame)
        for (horizon, model), frame in cost_frame.groupby(["horizon", "model"], sort=False):
            values = frame.sort_values("origin_date")["net_daily_return_approx"]
            mean = float(values.mean())
            std = float(values.std(ddof=1))
            sharpe = float(mean / std * np.sqrt(252)) if std and not pd.isna(std) else float("nan")
            summary_rows.append(
                {
                    "horizon": int(horizon),
                    "model": model,
                    "cost_bps": float(cost),
                    "window_count": len(frame),
                    "mean_turnover": float(frame["turnover"].mean()),
                    "mean_gross_daily_return": float(frame["gross_daily_return_approx"].mean()),
                    "mean_net_daily_return": mean,
                    "annualized_net_return_approx": mean * 252.0,
                    "annualized_net_vol_approx": std * np.sqrt(252) if not pd.isna(std) else float("nan"),
                    "net_sharpe_approx": sharpe,
                    "max_drawdown_approx": max_drawdown_from_log_returns(values),
                }
            )
    daily = pd.concat(daily_rows, ignore_index=True)
    summary = pd.DataFrame(summary_rows).sort_values(["horizon", "cost_bps", "mean_net_daily_return"], ascending=[True, True, False])
    return daily, summary


def purge_audit(data_path: Path, horizons: list[int], train_end: str, val_end: str) -> pd.DataFrame:
    raw = pd.read_csv(data_path)
    raw["date"] = pd.to_datetime(raw["date"])
    for column in ["open", "high", "low", "close", "volume"]:
        raw[column] = pd.to_numeric(raw[column], errors="coerce")
    raw = raw.dropna(subset=["open", "high", "low", "close"]).copy()
    features = build_financial_features(
        raw,
        horizons=horizons,
        market_symbols=sorted(raw["symbol"].unique()),
        train_end=train_end,
        val_end=val_end,
    )
    train_end_ts = pd.Timestamp(train_end)
    val_end_ts = pd.Timestamp(val_end)
    rows: list[dict] = []
    for horizon in horizons:
        target_col = f"target_return_{horizon}"
        target_end = features.groupby("symbol")["date"].shift(-int(horizon))
        frame = features[["symbol", "date", "split", target_col]].copy()
        frame["target_end_date"] = target_end
        frame = frame.dropna(subset=[target_col, "target_end_date"])
        train = frame[frame["split"] == "train"]
        val = frame[frame["split"] == "val"]
        train_val = frame[frame["split"].isin(["train", "val"])]
        test = frame[frame["split"] == "test"]
        test_dates = pd.Series(sorted(test["date"].dropna().unique()))
        embargo_cut = test_dates.iloc[min(len(test_dates) - 1, max(0, int(horizon) - 1))] if len(test_dates) else pd.NaT
        rows.append(
            {
                "horizon": int(horizon),
                "train_rows": len(train),
                "train_labels_cross_train_end": int((train["target_end_date"] > train_end_ts).sum()),
                "train_cross_rate": float((train["target_end_date"] > train_end_ts).mean()) if len(train) else np.nan,
                "val_rows": len(val),
                "val_labels_cross_val_end": int((val["target_end_date"] > val_end_ts).sum()),
                "val_cross_rate": float((val["target_end_date"] > val_end_ts).mean()) if len(val) else np.nan,
                "train_val_rows": len(train_val),
                "purged_train_val_rows": int((train_val["target_end_date"] <= val_end_ts).sum()),
                "purged_train_val_drop_rate": float((train_val["target_end_date"] > val_end_ts).mean()) if len(train_val) else np.nan,
                "test_rows": len(test),
                "embargo_test_cutoff": "" if pd.isna(embargo_cut) else pd.Timestamp(embargo_cut).date().isoformat(),
                "embargo_test_rows_dropped": int((test["date"] <= embargo_cut).sum()) if not pd.isna(embargo_cut) else 0,
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    args = parse_args()
    rng = np.random.default_rng(args.random_seed)
    directions_path = Path(args.directions)
    directions = pd.read_csv(directions_path)
    directions["origin_date"] = pd.to_datetime(directions["origin_date"])
    directions["horizon"] = pd.to_numeric(directions["horizon"], errors="coerce").astype(int)
    directions["true_return"] = pd.to_numeric(directions["true_return"], errors="coerce")
    directions["pred_return"] = pd.to_numeric(directions["pred_return"], errors="coerce")
    directions = directions[directions["horizon"].isin(args.horizons)].copy()
    if args.models is not None:
        directions = directions[directions["model"].isin(args.models)].copy()
    if directions.empty:
        raise SystemExit("No directions rows matched the requested horizons/models.")

    metrics_dir = PROJECT_ROOT / "results" / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    prefix = resolve_output_prefix(directions_path, args.output_prefix)

    rankic_rows = summarize_rank_ic(
        directions=directions,
        group_col="origin_date",
        min_assets=args.min_assets,
        long_short_fraction=args.long_short_fraction,
    )
    rankic_rows["horizon"] = rankic_rows["model"].str.extract(r"^h(\d+)_").astype(int)
    daily_summary = summarize_rankic_rows(rankic_rows, rng, args.bootstrap_samples)

    non_overlap_frames: list[pd.DataFrame] = []
    for horizon, frame in directions.groupby("horizon", sort=False):
        keep_dates = select_non_overlapping_dates(frame["origin_date"], int(horizon))
        non_overlap_frames.append(frame[frame["origin_date"].isin(keep_dates)].copy())
    non_overlap = pd.concat(non_overlap_frames, ignore_index=True)
    non_overlap_rankic = summarize_rank_ic(
        directions=non_overlap,
        group_col="origin_date",
        min_assets=args.min_assets,
        long_short_fraction=args.long_short_fraction,
    )
    non_overlap_rankic["horizon"] = non_overlap_rankic["model"].str.extract(r"^h(\d+)_").astype(int)
    non_overlap_summary = summarize_by_model(non_overlap_rankic)
    non_overlap_summary["horizon"] = non_overlap_summary["model"].str.extract(r"^h(\d+)_").astype(int)
    non_overlap_summary = non_overlap_summary.sort_values(["horizon", "mean_rank_ic"], ascending=[True, False])

    portfolio, holdings = build_position_frame(directions, args.long_short_fraction, args.min_assets)
    portfolio = add_turnover(portfolio, holdings)
    portfolio_daily, portfolio_summary = summarize_portfolio(portfolio, args.cost_bps)
    non_overlap_portfolio, non_overlap_holdings = build_position_frame(
        non_overlap,
        args.long_short_fraction,
        args.min_assets,
    )
    non_overlap_portfolio = add_turnover(non_overlap_portfolio, non_overlap_holdings)
    non_overlap_portfolio_daily, non_overlap_portfolio_summary = summarize_portfolio(
        non_overlap_portfolio,
        args.cost_bps,
        amortize_cost_by_horizon=True,
    )

    audit = purge_audit(Path(args.data), args.horizons, args.train_end, args.val_end)

    daily_summary_path = metrics_dir / f"{prefix}_daily_hac_bootstrap_summary.csv"
    non_overlap_rankic_path = metrics_dir / f"{prefix}_nonoverlap_rankic.csv"
    non_overlap_summary_path = metrics_dir / f"{prefix}_nonoverlap_summary.csv"
    portfolio_daily_path = metrics_dir / f"{prefix}_portfolio_daily.csv"
    portfolio_summary_path = metrics_dir / f"{prefix}_portfolio_summary.csv"
    non_overlap_portfolio_daily_path = metrics_dir / f"{prefix}_nonoverlap_portfolio_daily.csv"
    non_overlap_portfolio_summary_path = metrics_dir / f"{prefix}_nonoverlap_portfolio_summary.csv"
    purge_audit_path = metrics_dir / f"{prefix}_purge_audit.csv"
    report_path = metrics_dir / f"{prefix}_report.md"

    daily_summary.to_csv(daily_summary_path, index=False)
    non_overlap_rankic.to_csv(non_overlap_rankic_path, index=False)
    non_overlap_summary.to_csv(non_overlap_summary_path, index=False)
    portfolio_daily.to_csv(portfolio_daily_path, index=False)
    portfolio_summary.to_csv(portfolio_summary_path, index=False)
    non_overlap_portfolio_daily.to_csv(non_overlap_portfolio_daily_path, index=False)
    non_overlap_portfolio_summary.to_csv(non_overlap_portfolio_summary_path, index=False)
    audit.to_csv(purge_audit_path, index=False)

    display_daily = daily_summary[
        [
            "horizon",
            "model",
            "window_count",
            "mean_rank_ic",
            "rank_ic_hac_t",
            "rank_ic_block_ci_low",
            "rank_ic_block_ci_high",
            "mean_long_short_spread",
            "spread_hac_t",
        ]
    ].sort_values(["horizon", "mean_rank_ic"], ascending=[True, False])
    display_nonoverlap = non_overlap_summary[
        [
            "horizon",
            "model",
            "window_count",
            "mean_rank_ic",
            "positive_rank_ic_rate",
            "mean_long_short_spread",
            "mean_directional_accuracy",
        ]
    ].sort_values(["horizon", "mean_rank_ic"], ascending=[True, False])
    cost_10 = portfolio_summary[portfolio_summary["cost_bps"] == 10.0][
        [
            "horizon",
            "model",
            "cost_bps",
            "mean_turnover",
            "mean_net_daily_return",
            "annualized_net_return_approx",
            "net_sharpe_approx",
            "max_drawdown_approx",
        ]
    ].sort_values(["horizon", "mean_net_daily_return"], ascending=[True, False])
    non_overlap_cost_10 = non_overlap_portfolio_summary[non_overlap_portfolio_summary["cost_bps"] == 10.0][
        [
            "horizon",
            "model",
            "cost_bps",
            "mean_turnover",
            "mean_net_daily_return",
            "annualized_net_return_approx",
            "net_sharpe_approx",
            "max_drawdown_approx",
        ]
    ].sort_values(["horizon", "mean_net_daily_return"], ascending=[True, False])

    report_lines = [
        "# P4 Robustness Audit",
        "",
        f"directions: `{directions_path}`",
        f"horizons: `{args.horizons}`",
        f"long_short_fraction: `{args.long_short_fraction}`",
        "",
        "## Daily HAC / Block Bootstrap",
        "",
        safe_markdown_table(display_daily),
        "",
        "## Non-overlapping Origin Dates",
        "",
        safe_markdown_table(display_nonoverlap),
        "",
        "## Cost-adjusted Long-short, 10 bps",
        "",
        safe_markdown_table(cost_10),
        "",
        "## Non-overlap Cost-adjusted Long-short, 10 bps",
        "",
        safe_markdown_table(non_overlap_cost_10),
        "",
        "## Purge / Embargo Audit",
        "",
        safe_markdown_table(audit),
        "",
        "Interpretation: robustness research output only, not investment advice.",
    ]
    report_path.write_text("\n".join(report_lines) + "\n", encoding="utf-8")

    print(display_daily.to_string(index=False))
    print("\nNon-overlap summary:")
    print(display_nonoverlap.to_string(index=False))
    print("\nCost-adjusted summary, 10 bps:")
    print(cost_10.to_string(index=False))
    print("\nNon-overlap cost-adjusted summary, 10 bps:")
    print(non_overlap_cost_10.to_string(index=False))
    print(f"\nSaved daily HAC/bootstrap summary: {daily_summary_path}")
    print(f"Saved non-overlap RankIC: {non_overlap_rankic_path}")
    print(f"Saved non-overlap summary: {non_overlap_summary_path}")
    print(f"Saved portfolio daily: {portfolio_daily_path}")
    print(f"Saved portfolio summary: {portfolio_summary_path}")
    print(f"Saved non-overlap portfolio daily: {non_overlap_portfolio_daily_path}")
    print(f"Saved non-overlap portfolio summary: {non_overlap_portfolio_summary_path}")
    print(f"Saved purge audit: {purge_audit_path}")
    print(f"Saved report: {report_path}")


if __name__ == "__main__":
    main()
