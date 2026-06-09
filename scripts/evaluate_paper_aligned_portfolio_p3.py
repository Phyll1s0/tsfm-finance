from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "P3 portfolio audit for paper-aligned directions: transaction costs, "
            "turnover, drawdown, and non-overlap checks."
        )
    )
    parser.add_argument("--directions", nargs="+", required=True)
    parser.add_argument("--models", nargs="+", default=None)
    parser.add_argument("--long-short-fraction", type=float, default=0.2)
    parser.add_argument("--cost-bps", type=float, nargs="+", default=[0.0, 5.0, 10.0, 25.0])
    parser.add_argument("--min-assets-stock", type=int, default=8)
    parser.add_argument("--min-assets-etf", type=int, default=12)
    parser.add_argument("--rebalance-step-days", type=float, default=5.0)
    parser.add_argument("--long-short-gross", type=float, default=1.0)
    parser.add_argument(
        "--output-prefix",
        default=str(PROJECT_ROOT / "results" / "metrics" / "p3_paper_aligned_portfolio_audit"),
    )
    return parser.parse_args()


def resolve_path(path: str | Path) -> Path:
    path = Path(path)
    return path if path.is_absolute() else PROJECT_ROOT / path


def infer_horizon(path: Path, frame: pd.DataFrame) -> int:
    if "horizon" in frame.columns and frame["horizon"].notna().any():
        return int(pd.to_numeric(frame["horizon"], errors="coerce").dropna().iloc[0])
    match = re.search(r"_h(\d+)_", path.name)
    if not match:
        raise ValueError(f"Cannot infer horizon from {path}")
    return int(match.group(1))


def infer_universe(path: Path) -> str:
    name = path.name
    if "_etf_" in name:
        return "personal_etfs"
    if "_stock_" in name:
        return "personal_stocks"
    return "unknown"


def normalize_directions(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path)
    horizon = infer_horizon(path, frame)
    universe = infer_universe(path)
    if "target_start" in frame.columns:
        rebalance_date = pd.to_datetime(frame["target_start"])
    elif "origin_date" in frame.columns:
        rebalance_date = pd.to_datetime(frame["origin_date"])
    elif "context_end" in frame.columns:
        rebalance_date = pd.to_datetime(frame["context_end"])
    else:
        raise ValueError(f"{path} has no target_start/origin_date/context_end column.")

    if "target_end" in frame.columns:
        target_end = pd.to_datetime(frame["target_end"])
    else:
        target_end = rebalance_date + pd.to_timedelta(horizon, unit="D")

    required = {"symbol", "model", "true_return", "pred_return"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"{path} is missing columns: {sorted(missing)}")

    out = frame[["symbol", "model", "true_return", "pred_return"]].copy()
    out["universe"] = universe
    out["horizon"] = horizon
    out["rebalance_date"] = rebalance_date
    out["target_end"] = target_end
    out["true_return"] = pd.to_numeric(out["true_return"], errors="coerce")
    out["pred_return"] = pd.to_numeric(out["pred_return"], errors="coerce")
    out = out.dropna(subset=["symbol", "model", "rebalance_date", "target_end", "true_return", "pred_return"])
    out = out[out["model"] != "zero_return"].copy()
    return out


def min_assets_for_universe(universe: str, min_stock: int, min_etf: int) -> int:
    if universe == "personal_etfs":
        return min_etf
    return min_stock


def build_positions(
    directions: pd.DataFrame,
    long_short_fraction: float,
    long_short_gross: float,
    min_assets_stock: int,
    min_assets_etf: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    event_rows: list[dict] = []
    holding_rows: list[dict] = []
    if not 0 < long_short_fraction <= 0.5:
        raise ValueError("long_short_fraction must be in (0, 0.5].")
    if long_short_gross <= 0:
        raise ValueError("long_short_gross must be positive.")

    keys = ["universe", "horizon", "model", "rebalance_date"]
    for (universe, horizon, model, rebalance_date), frame in directions.groupby(keys, sort=False):
        frame = frame.drop_duplicates("symbol", keep="last").copy()
        min_assets = min_assets_for_universe(str(universe), min_assets_stock, min_assets_etf)
        if len(frame) < min_assets or frame["pred_return"].nunique(dropna=True) < 2:
            continue
        side_count = max(1, int(np.floor(len(frame) * long_short_fraction)))
        ordered = frame.sort_values("pred_return", ascending=False)
        long = ordered.head(side_count).copy()
        short = ordered.tail(side_count).copy()
        long_weight = (long_short_gross / 2.0) / side_count
        short_weight = -(long_short_gross / 2.0) / side_count
        long_leg_return = float((long["true_return"] * long_weight).sum())
        short_leg_return = float((short["true_return"] * short_weight).sum())
        gross_holding_return = long_leg_return + short_leg_return
        target_end = pd.to_datetime(frame["target_end"]).max()

        event_rows.append(
            {
                "universe": universe,
                "horizon": int(horizon),
                "model": model,
                "strategy": "long_short_gross1",
                "rebalance_date": pd.Timestamp(rebalance_date),
                "target_end": target_end,
                "asset_count": int(len(frame)),
                "side_count": int(side_count),
                "gross_exposure": float(long_short_gross),
                "long_leg_return": long_leg_return,
                "short_leg_return": short_leg_return,
                "gross_holding_return": gross_holding_return,
            }
        )
        for _, row in long.iterrows():
            holding_rows.append(
                {
                    "universe": universe,
                    "horizon": int(horizon),
                    "model": model,
                    "strategy": "long_short_gross1",
                    "rebalance_date": pd.Timestamp(rebalance_date),
                    "symbol": row["symbol"],
                    "weight": float(long_weight),
                }
            )
        for _, row in short.iterrows():
            holding_rows.append(
                {
                    "universe": universe,
                    "horizon": int(horizon),
                    "model": model,
                    "strategy": "long_short_gross1",
                    "rebalance_date": pd.Timestamp(rebalance_date),
                    "symbol": row["symbol"],
                    "weight": float(short_weight),
                }
            )
    return pd.DataFrame(event_rows), pd.DataFrame(holding_rows)


def add_turnover(events: pd.DataFrame, holdings: pd.DataFrame) -> pd.DataFrame:
    if events.empty:
        return events.assign(turnover=np.nan)
    out_frames: list[pd.DataFrame] = []
    group_cols = ["universe", "horizon", "model", "strategy"]
    for key, event_group in events.groupby(group_cols, sort=False):
        mask = np.ones(len(holdings), dtype=bool)
        for col, value in zip(group_cols, key, strict=True):
            mask &= holdings[col].to_numpy() == value
        hold_group = holdings[mask].copy()
        event_group = event_group.sort_values("rebalance_date").copy()
        previous: pd.Series | None = None
        turnovers: dict[pd.Timestamp, float] = {}
        for date in event_group["rebalance_date"]:
            current = hold_group[hold_group["rebalance_date"] == date].set_index("symbol")["weight"]
            if previous is None:
                turnovers[pd.Timestamp(date)] = float(current.abs().sum())
            else:
                aligned = pd.concat([previous.rename("prev"), current.rename("curr")], axis=1).fillna(0.0)
                turnovers[pd.Timestamp(date)] = float((aligned["curr"] - aligned["prev"]).abs().sum())
            previous = current
        event_group["turnover"] = event_group["rebalance_date"].map(turnovers)
        out_frames.append(event_group)
    return pd.concat(out_frames, ignore_index=True)


def select_non_overlap(events: pd.DataFrame, holdings: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    selected_events: list[pd.DataFrame] = []
    group_cols = ["universe", "horizon", "model", "strategy"]
    for _, group in events.sort_values("rebalance_date").groupby(group_cols, sort=False):
        last_end: pd.Timestamp | None = None
        keep_rows = []
        for idx, row in group.iterrows():
            rebalance_date = pd.Timestamp(row["rebalance_date"])
            if last_end is None or rebalance_date > last_end:
                keep_rows.append(idx)
                last_end = pd.Timestamp(row["target_end"])
        selected_events.append(group.loc[keep_rows].copy())
    if not selected_events:
        return events.iloc[0:0].copy(), holdings.iloc[0:0].copy()
    selected = pd.concat(selected_events, ignore_index=True)
    key_cols = ["universe", "horizon", "model", "strategy", "rebalance_date"]
    keep_keys = selected[key_cols].drop_duplicates()
    selected_holdings = holdings.merge(keep_keys, on=key_cols, how="inner")
    return selected, selected_holdings


def max_drawdown(log_returns: pd.Series) -> float:
    values = pd.to_numeric(log_returns, errors="coerce").fillna(0.0).to_numpy(dtype=float)
    if len(values) == 0:
        return float("nan")
    wealth = np.exp(np.cumsum(values))
    running_max = np.maximum.accumulate(wealth)
    drawdown = wealth / running_max - 1.0
    return float(drawdown.min())


def summarize_events(
    events: pd.DataFrame,
    cost_bps: list[float],
    mode: str,
    rebalance_step_days: float,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if events.empty:
        return pd.DataFrame(), pd.DataFrame()
    all_events: list[pd.DataFrame] = []
    summary_rows: list[dict] = []
    for cost in cost_bps:
        frame = events.copy()
        cost_rate = float(cost) / 10000.0
        frame["cost_bps"] = float(cost)
        frame["transaction_cost"] = frame["turnover"].fillna(0.0) * cost_rate
        frame["net_holding_return"] = frame["gross_holding_return"] - frame["transaction_cost"]
        frame["net_daily_return_approx"] = frame["net_holding_return"] / frame["horizon"].astype(float)
        if mode == "overlap":
            period_days = float(rebalance_step_days)
        elif mode == "nonoverlap":
            period_days = frame["horizon"].astype(float)
        else:
            raise ValueError(f"Unknown mode: {mode}")
        frame["mode"] = mode
        frame["period_days_for_drawdown"] = period_days
        frame["period_net_return_approx"] = frame["net_daily_return_approx"] * period_days
        all_events.append(frame)

        for keys, group in frame.groupby(["universe", "horizon", "model", "strategy"], sort=False):
            universe, horizon, model, strategy = keys
            group = group.sort_values("rebalance_date")
            daily = group["net_daily_return_approx"]
            period = group["period_net_return_approx"]
            daily_mean = float(daily.mean())
            daily_std = float(daily.std(ddof=1))
            sharpe = float(daily_mean / daily_std * np.sqrt(252.0)) if daily_std and not pd.isna(daily_std) else float("nan")
            summary_rows.append(
                {
                    "mode": mode,
                    "universe": universe,
                    "horizon": int(horizon),
                    "model": model,
                    "strategy": strategy,
                    "cost_bps": float(cost),
                    "window_count": int(len(group)),
                    "mean_asset_count": float(group["asset_count"].mean()),
                    "mean_side_count": float(group["side_count"].mean()),
                    "mean_turnover": float(group["turnover"].mean()),
                    "mean_gross_holding_return": float(group["gross_holding_return"].mean()),
                    "mean_net_holding_return": float(group["net_holding_return"].mean()),
                    "mean_net_daily_return": daily_mean,
                    "annualized_net_return_approx": daily_mean * 252.0,
                    "annualized_net_vol_approx": daily_std * np.sqrt(252.0) if not pd.isna(daily_std) else float("nan"),
                    "net_sharpe_approx": sharpe,
                    "max_drawdown_approx": max_drawdown(period),
                    "positive_period_rate": float((group["net_holding_return"] > 0).mean()),
                }
            )
    return pd.concat(all_events, ignore_index=True), pd.DataFrame(summary_rows)


def markdown_table(frame: pd.DataFrame) -> str:
    columns = list(frame.columns)
    lines = [
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join(["---"] * len(columns)) + " |",
    ]
    for _, row in frame.iterrows():
        values: list[str] = []
        for col in columns:
            value = row[col]
            if isinstance(value, (float, np.floating)):
                values.append("" if pd.isna(value) else f"{float(value):.6g}")
            else:
                values.append(str(value))
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines)


def compact_summary(summary: pd.DataFrame, cost_bps: float, universe: str | None = None) -> pd.DataFrame:
    frame = summary[summary["cost_bps"] == cost_bps].copy()
    if universe is not None:
        frame = frame[frame["universe"] == universe].copy()
    keep = [
        "mode",
        "universe",
        "horizon",
        "model",
        "window_count",
        "mean_turnover",
        "mean_net_holding_return",
        "annualized_net_return_approx",
        "net_sharpe_approx",
        "max_drawdown_approx",
        "positive_period_rate",
    ]
    return frame[keep].sort_values(
        ["mode", "universe", "horizon", "annualized_net_return_approx"],
        ascending=[True, True, True, False],
    )


def main() -> None:
    args = parse_args()
    frames = [normalize_directions(resolve_path(path)) for path in args.directions]
    directions = pd.concat(frames, ignore_index=True)
    if args.models:
        directions = directions[directions["model"].isin(args.models)].copy()
    if directions.empty:
        raise SystemExit("No directions rows after filtering.")

    events, holdings = build_positions(
        directions,
        long_short_fraction=args.long_short_fraction,
        long_short_gross=args.long_short_gross,
        min_assets_stock=args.min_assets_stock,
        min_assets_etf=args.min_assets_etf,
    )
    events = add_turnover(events, holdings)
    non_overlap_events, non_overlap_holdings = select_non_overlap(events, holdings)
    non_overlap_events = add_turnover(non_overlap_events, non_overlap_holdings)

    overlap_event_costs, overlap_summary = summarize_events(
        events,
        cost_bps=args.cost_bps,
        mode="overlap",
        rebalance_step_days=args.rebalance_step_days,
    )
    non_overlap_event_costs, non_overlap_summary = summarize_events(
        non_overlap_events,
        cost_bps=args.cost_bps,
        mode="nonoverlap",
        rebalance_step_days=args.rebalance_step_days,
    )
    summary = pd.concat([overlap_summary, non_overlap_summary], ignore_index=True)
    event_costs = pd.concat([overlap_event_costs, non_overlap_event_costs], ignore_index=True)

    output_prefix = resolve_path(args.output_prefix)
    output_prefix.parent.mkdir(parents=True, exist_ok=True)
    events_path = output_prefix.with_name(output_prefix.name + "_events.csv")
    holdings_path = output_prefix.with_name(output_prefix.name + "_holdings.csv")
    event_costs_path = output_prefix.with_name(output_prefix.name + "_event_costs.csv")
    summary_path = output_prefix.with_name(output_prefix.name + "_summary.csv")
    report_path = output_prefix.with_suffix(".md")
    events.to_csv(events_path, index=False)
    holdings.to_csv(holdings_path, index=False)
    event_costs.to_csv(event_costs_path, index=False)
    summary.to_csv(summary_path, index=False)

    cost_10_all = compact_summary(summary, cost_bps=10.0)
    cost_10_etf = compact_summary(summary, cost_bps=10.0, universe="personal_etfs")
    h20_etf = cost_10_etf[cost_10_etf["horizon"] == 20].copy()
    report_lines = [
        "# P3 Portfolio Audit",
        "",
        f"directions files: `{len(args.directions)}`",
        f"long_short_fraction: `{args.long_short_fraction}`",
        f"long_short_gross: `{args.long_short_gross}`",
        f"rebalance_step_days: `{args.rebalance_step_days}`",
        "",
        "The strategy is a research long-short portfolio: top predicted assets long, bottom predicted assets short, gross exposure = 1. It is not investment advice.",
        "",
        "## 10 bps summary",
        "",
        markdown_table(cost_10_all),
        "",
        "## Focus: ETF h20, 10 bps",
        "",
        markdown_table(h20_etf),
        "",
        f"Saved events: `{events_path.relative_to(PROJECT_ROOT)}`",
        f"Saved event costs: `{event_costs_path.relative_to(PROJECT_ROOT)}`",
        f"Saved summary: `{summary_path.relative_to(PROJECT_ROOT)}`",
    ]
    report_path.write_text("\n".join(report_lines) + "\n", encoding="utf-8")

    print("10 bps summary:")
    print(cost_10_all.to_string(index=False))
    print("\nETF h20 focus:")
    print(h20_etf.to_string(index=False))
    print(f"\nSaved report: {report_path}")


if __name__ == "__main__":
    main()
