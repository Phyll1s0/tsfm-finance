from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
METRICS = PROJECT_ROOT / "results" / "metrics"

PREFIX_BY_MODEL = {
    "d16_tiny_rank_mean_ensemble": "p60_patchtst_tiny_robust_all_a_300_h5_h20_h30_ctx60_p15s15_dm16_l1",
    "dm32_rank_mean_ensemble": "p60_patchtst_capacity_dm32_l1_rank0_e1_all_a_300_h5_h20_h30_ctx60_p15s15",
    "date_rank_finetune_rank_mean_ensemble": "p60_patchtst_date_rank_finetune_from_random_all_a_300_h5_h20_h30_ctx60_p15s15_dm16_l1_rw0003_lr2e4",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="P60.5 Qlib-style investment simulation for locked PatchTST signals.")
    parser.add_argument("--metrics-dir", type=Path, default=METRICS)
    parser.add_argument(
        "--selection",
        type=Path,
        default=METRICS / "p60_patchtst_locked_model_horizon_selector_selection.csv",
    )
    parser.add_argument("--policy", default="dev_mean_net_selector")
    parser.add_argument("--seeds", type=int, nargs="+", default=[7, 42, 2026])
    parser.add_argument("--split", default="test")
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--drop-n", type=int, default=5)
    parser.add_argument("--cost-bps", type=float, nargs="+", default=[0.0, 5.0, 10.0, 25.0])
    parser.add_argument("--min-assets", type=int, default=50)
    parser.add_argument("--frozen-tail-dates", type=int, default=120)
    parser.add_argument("--output-prefix", default="p60_qlib_style_investment_simulation")
    return parser.parse_args()


def fmt(value: object, digits: int = 6) -> str:
    if value is None or pd.isna(value):
        return "nan"
    if isinstance(value, (float, np.floating)):
        return f"{float(value):.{digits}g}"
    return str(value)


def markdown_table(frame: pd.DataFrame, columns: list[str], max_rows: int | None = None) -> str:
    if frame.empty:
        return "(empty)"
    view = frame[columns].head(max_rows) if max_rows else frame[columns]
    lines = ["|" + "|".join(columns) + "|", "|" + "|".join(["---"] * len(columns)) + "|"]
    for _, row in view.iterrows():
        lines.append("|" + "|".join(fmt(row[col]) for col in columns) + "|")
    return "\n".join(lines)


def load_locked_selection(path: Path, policy: str) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(path)
    frame = pd.read_csv(path)
    required = {"policy", "horizon", "model_label", "strategy"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"selection file missing columns: {sorted(missing)}")
    selected = frame[frame["policy"].astype(str) == policy].copy()
    if selected.empty:
        raise ValueError(f"no rows found for policy={policy!r}")
    selected["horizon"] = pd.to_numeric(selected["horizon"], errors="coerce").astype(int)
    return selected[["policy", "horizon", "model_label", "strategy"]].drop_duplicates()


def load_model_seed_directions(metrics_dir: Path, model_label: str, seeds: list[int], split: str) -> pd.DataFrame:
    prefix = PREFIX_BY_MODEL.get(model_label)
    if not prefix:
        raise KeyError(f"missing directions prefix for locked model {model_label!r}")
    frames: list[pd.DataFrame] = []
    usecols = ["split", "symbol", "origin_date", "horizon", "true_return", "pred_score"]
    for seed in seeds:
        path = metrics_dir / f"{prefix}_seed{int(seed)}_directions.csv"
        if not path.exists():
            raise FileNotFoundError(path)
        frame = pd.read_csv(path, usecols=usecols)
        frame = frame[frame["split"].astype(str) == split].copy()
        frame["seed"] = int(seed)
        frame["model_label"] = model_label
        frame["symbol"] = frame["symbol"].astype(str)
        frame["origin_date"] = pd.to_datetime(frame["origin_date"], errors="coerce")
        frame["horizon"] = pd.to_numeric(frame["horizon"], errors="coerce").astype(int)
        frame["true_return"] = pd.to_numeric(frame["true_return"], errors="coerce")
        frame["pred_score"] = pd.to_numeric(frame["pred_score"], errors="coerce")
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def build_rank_mean(frame: pd.DataFrame) -> pd.DataFrame:
    keys = ["model_label", "seed", "origin_date", "horizon"]
    ranked = frame.copy()
    ranked["score_rank_pct"] = ranked.groupby(keys, sort=False)["pred_score"].rank(method="average", pct=True) - 0.5
    return (
        ranked.groupby(["model_label", "symbol", "origin_date", "horizon"], as_index=False)
        .agg(
            true_return=("true_return", "mean"),
            score=("score_rank_pct", "mean"),
            seed_count=("seed", "nunique"),
        )
        .replace([np.inf, -np.inf], np.nan)
        .dropna(subset=["true_return", "score"])
    )


def build_locked_directions(selection: pd.DataFrame, metrics_dir: Path, seeds: list[int], split: str, frozen_tail_dates: int) -> pd.DataFrame:
    loaded: dict[str, pd.DataFrame] = {}
    parts: list[pd.DataFrame] = []
    for _, row in selection.iterrows():
        model_label = str(row["model_label"])
        horizon = int(row["horizon"])
        if model_label not in loaded:
            loaded[model_label] = build_rank_mean(load_model_seed_directions(metrics_dir, model_label, seeds, split))
        part = loaded[model_label][loaded[model_label]["horizon"].eq(horizon)].copy()
        part["locked_policy"] = str(row["policy"])
        part["locked_model"] = model_label
        part["locked_strategy_from_p60_2m"] = str(row["strategy"])
        parts.append(part)
    directions = pd.concat(parts, ignore_index=True)
    directions["period"] = "dev_test"
    for horizon, group in directions.groupby("horizon", sort=False):
        dates = pd.Series(group["origin_date"].dropna().sort_values().unique())
        frozen_dates = set(pd.to_datetime(dates.tail(frozen_tail_dates)))
        directions.loc[directions["horizon"].eq(horizon) & directions["origin_date"].isin(frozen_dates), "period"] = (
            f"frozen_tail_{min(frozen_tail_dates, len(dates))}"
        )
    directions["simulation_model"] = "p60_2m_locked_selector"
    return directions


def target_end_date(origin_date: pd.Timestamp, horizon: int) -> pd.Timestamp:
    return pd.Timestamp(origin_date) + pd.offsets.BDay(int(horizon))


def append_holdings(
    rows: list[dict[str, object]],
    base: dict[str, object],
    frame: pd.DataFrame,
    weights: pd.Series,
    side: str,
) -> None:
    for rank, (_, row) in enumerate(frame.iterrows(), start=1):
        weight = float(weights.loc[row["symbol"]])
        rows.append(
            {
                **base,
                "symbol": row["symbol"],
                "side": side,
                "rank": rank,
                "weight": weight,
                "score": float(row["score"]),
                "true_return": float(row["true_return"]),
            }
        )


def event_base(model: str, horizon: int, strategy: str, origin_date: pd.Timestamp, period: str, asset_count: int, selected_count: int) -> dict[str, object]:
    return {
        "model_label": model,
        "horizon": int(horizon),
        "strategy": strategy,
        "origin_date": pd.Timestamp(origin_date),
        "target_end": target_end_date(pd.Timestamp(origin_date), int(horizon)),
        "period": period,
        "asset_count": int(asset_count),
        "selected_count": int(selected_count),
        "gross_exposure": 1.0,
    }


def choose_topdrop_symbols(sorted_symbols: list[str], previous: set[str] | None, top_k: int, drop_n: int) -> set[str]:
    top_k = min(top_k, len(sorted_symbols))
    if previous is None:
        return set(sorted_symbols[:top_k])
    valid_previous = [symbol for symbol in sorted_symbols if symbol in previous]
    rank = {symbol: idx for idx, symbol in enumerate(sorted_symbols)}
    kept = sorted(valid_previous, key=lambda symbol: rank[symbol])[: max(top_k - drop_n, 0)]
    selected = list(kept)
    for symbol in sorted_symbols:
        if symbol in selected:
            continue
        selected.append(symbol)
        if len(selected) >= top_k:
            break
    return set(selected[:top_k])


def build_events_and_holdings(directions: pd.DataFrame, top_k: int, drop_n: int, min_assets: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    event_rows: list[dict[str, object]] = []
    holding_rows: list[dict[str, object]] = []
    previous_topdrop: dict[tuple[int, str], set[str] | None] = {}
    for (horizon, origin_date), group in directions.groupby(["horizon", "origin_date"], sort=True):
        clean = group.drop_duplicates("symbol", keep="last").dropna(subset=["true_return", "score"]).copy()
        if len(clean) < min_assets or clean["score"].nunique(dropna=True) < 2:
            continue
        clean = clean.sort_values(["score", "symbol"], ascending=[False, True], kind="mergesort").reset_index(drop=True)
        model = str(clean["simulation_model"].iloc[0])
        period = str(clean["period"].iloc[0])
        k = min(top_k, len(clean))
        top = clean.head(k).copy()
        bottom = clean.tail(k).copy()

        top_weights = pd.Series(1.0 / k, index=top["symbol"].astype(str))
        base = event_base(model, int(horizon), f"top{top_k}", pd.Timestamp(origin_date), period, len(clean), k)
        gross = float(sum(top.set_index("symbol")["true_return"] * top_weights))
        event_rows.append({**base, "gross_holding_return": gross, "long_leg_return": gross, "short_leg_return": 0.0})
        append_holdings(holding_rows, base, top, top_weights, "long")

        key = (int(horizon), f"top{top_k}_drop{drop_n}")
        chosen = choose_topdrop_symbols(clean["symbol"].astype(str).tolist(), previous_topdrop.get(key), k, min(drop_n, k))
        previous_topdrop[key] = chosen
        topdrop = clean[clean["symbol"].isin(chosen)].copy()
        topdrop = topdrop.sort_values(["score", "symbol"], ascending=[False, True], kind="mergesort")
        topdrop_weights = pd.Series(1.0 / len(topdrop), index=topdrop["symbol"].astype(str))
        base = event_base(model, int(horizon), f"top{top_k}_drop{drop_n}", pd.Timestamp(origin_date), period, len(clean), len(topdrop))
        gross = float(sum(topdrop.set_index("symbol")["true_return"] * topdrop_weights))
        event_rows.append({**base, "gross_holding_return": gross, "long_leg_return": gross, "short_leg_return": 0.0})
        append_holdings(holding_rows, base, topdrop, topdrop_weights, "long")

        long_weights = pd.Series(0.5 / k, index=top["symbol"].astype(str))
        short_weights = pd.Series(-0.5 / k, index=bottom["symbol"].astype(str))
        base = event_base(
            model,
            int(horizon),
            f"long_short_top_bottom{top_k}",
            pd.Timestamp(origin_date),
            period,
            len(clean),
            2 * k,
        )
        long_return = float(sum(top.set_index("symbol")["true_return"] * long_weights))
        short_return = float(sum(bottom.set_index("symbol")["true_return"] * short_weights))
        event_rows.append(
            {
                **base,
                "gross_holding_return": long_return + short_return,
                "long_leg_return": long_return,
                "short_leg_return": short_return,
            }
        )
        append_holdings(holding_rows, base, top, long_weights, "long")
        append_holdings(holding_rows, base, bottom, short_weights, "short")
    return pd.DataFrame(event_rows), pd.DataFrame(holding_rows)


def add_turnover(events: pd.DataFrame, holdings: pd.DataFrame) -> pd.DataFrame:
    if events.empty:
        return events.assign(turnover=np.nan)
    out: list[pd.DataFrame] = []
    for key, event_group in events.groupby(["model_label", "horizon", "strategy"], sort=False):
        model, horizon, strategy = key
        hold_group = holdings[
            holdings["model_label"].eq(model)
            & holdings["horizon"].eq(horizon)
            & holdings["strategy"].eq(strategy)
        ].copy()
        event_group = event_group.sort_values("origin_date").copy()
        previous: pd.Series | None = None
        turnovers: dict[pd.Timestamp, float] = {}
        for origin_date in event_group["origin_date"]:
            current = hold_group[hold_group["origin_date"].eq(origin_date)].set_index("symbol")["weight"]
            if previous is None:
                turnover = float(current.abs().sum())
            else:
                aligned = pd.concat([previous.rename("prev"), current.rename("curr")], axis=1).fillna(0.0)
                turnover = float((aligned["curr"] - aligned["prev"]).abs().sum())
            turnovers[pd.Timestamp(origin_date)] = turnover
            previous = current
        event_group["turnover"] = event_group["origin_date"].map(turnovers)
        out.append(event_group)
    return pd.concat(out, ignore_index=True)


def select_nonoverlap(events: pd.DataFrame, holdings: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    selected_events: list[pd.DataFrame] = []
    for _, group in events.sort_values("origin_date").groupby(["model_label", "horizon", "strategy"], sort=False):
        last_end: pd.Timestamp | None = None
        keep_idx: list[int] = []
        for idx, row in group.iterrows():
            origin_date = pd.Timestamp(row["origin_date"])
            if last_end is None or origin_date >= last_end:
                keep_idx.append(idx)
                last_end = pd.Timestamp(row["target_end"])
        selected_events.append(group.loc[keep_idx].copy())
    if not selected_events:
        return events.iloc[0:0].copy(), holdings.iloc[0:0].copy()
    selected = pd.concat(selected_events, ignore_index=True)
    keep = selected[["model_label", "horizon", "strategy", "origin_date"]].drop_duplicates()
    selected_holdings = holdings.merge(keep, on=["model_label", "horizon", "strategy", "origin_date"], how="inner")
    return selected, selected_holdings


def max_drawdown(log_returns: pd.Series) -> float:
    values = pd.to_numeric(log_returns, errors="coerce").fillna(0.0).to_numpy(dtype=float)
    if len(values) == 0:
        return float("nan")
    wealth = np.exp(np.cumsum(values))
    running_max = np.maximum.accumulate(wealth)
    return float((wealth / running_max - 1.0).min())


def summarize(events: pd.DataFrame, mode: str, cost_bps_values: list[float]) -> tuple[pd.DataFrame, pd.DataFrame]:
    event_frames: list[pd.DataFrame] = []
    rows: list[dict[str, object]] = []
    for cost_bps in cost_bps_values:
        frame = events.copy()
        frame["mode"] = mode
        frame["cost_bps"] = float(cost_bps)
        frame["transaction_cost"] = frame["turnover"].fillna(0.0) * float(cost_bps) / 10_000.0
        frame["net_holding_return"] = frame["gross_holding_return"] - frame["transaction_cost"]
        frame["net_daily_return_approx"] = frame["net_holding_return"] / frame["horizon"].astype(float)
        frame["drawdown_log_return"] = np.where(
            frame["mode"].eq("overlap"),
            frame["net_daily_return_approx"],
            frame["net_holding_return"],
        )
        event_frames.append(frame)
        scopes = [("all", frame)]
        scopes.extend((str(period), group.copy()) for period, group in frame.groupby("period", sort=False))
        for period_scope, scope in scopes:
            for (model_label, horizon, strategy), group in scope.groupby(["model_label", "horizon", "strategy"], sort=False):
                daily = group.sort_values("origin_date")["net_daily_return_approx"]
                daily_mean = float(daily.mean())
                daily_std = float(daily.std(ddof=1))
                annual_return = daily_mean * 252.0
                annual_vol = daily_std * np.sqrt(252.0) if not pd.isna(daily_std) else np.nan
                ir = annual_return / annual_vol if annual_vol and not pd.isna(annual_vol) else np.nan
                rows.append(
                    {
                        "mode": mode,
                        "period_scope": period_scope,
                        "model_label": model_label,
                        "horizon": int(horizon),
                        "strategy": strategy,
                        "cost_bps": float(cost_bps),
                        "window_count": int(len(group)),
                        "mean_asset_count": float(group["asset_count"].mean()),
                        "mean_selected_count": float(group["selected_count"].mean()),
                        "mean_turnover": float(group["turnover"].mean()),
                        "mean_gross_holding_return": float(group["gross_holding_return"].mean()),
                        "mean_net_holding_return": float(group["net_holding_return"].mean()),
                        "AER_annualized_excess_return": annual_return,
                        "annualized_volatility": annual_vol,
                        "IR_information_ratio": ir,
                        "max_drawdown": max_drawdown(group["drawdown_log_return"]),
                        "positive_period_rate": float((group["net_holding_return"] > 0).mean()),
                    }
                )
    return pd.concat(event_frames, ignore_index=True), pd.DataFrame(rows)


def add_comparison(summary: pd.DataFrame) -> pd.DataFrame:
    main = summary[
        (summary["mode"].eq("nonoverlap"))
        & (summary["cost_bps"].astype(float).eq(10.0))
        & (summary["period_scope"].isin(["all", "dev_test"]) | summary["period_scope"].str.startswith("frozen_tail"))
    ].copy()
    rows: list[dict[str, object]] = []
    for (period_scope, horizon), group in main.groupby(["period_scope", "horizon"], sort=True):
        top = group[group["strategy"].str.match(r"top\d+$")].copy()
        drop = group[group["strategy"].str.contains("_drop")].copy()
        long_short = group[group["strategy"].str.startswith("long_short")].copy()
        top_row = top.iloc[0] if not top.empty else None
        drop_row = drop.iloc[0] if not drop.empty else None
        ls_row = long_short.iloc[0] if not long_short.empty else None
        row: dict[str, object] = {"period_scope": period_scope, "horizon": int(horizon)}
        if top_row is not None:
            row.update(
                {
                    "top_AER": top_row["AER_annualized_excess_return"],
                    "top_IR": top_row["IR_information_ratio"],
                    "top_turnover": top_row["mean_turnover"],
                    "top_drawdown": top_row["max_drawdown"],
                }
            )
        if drop_row is not None:
            row.update(
                {
                    "topdrop_AER": drop_row["AER_annualized_excess_return"],
                    "topdrop_IR": drop_row["IR_information_ratio"],
                    "topdrop_turnover": drop_row["mean_turnover"],
                    "topdrop_drawdown": drop_row["max_drawdown"],
                    "topdrop_minus_top_AER": drop_row["AER_annualized_excess_return"] - (top_row["AER_annualized_excess_return"] if top_row is not None else np.nan),
                    "topdrop_turnover_reduction": (top_row["mean_turnover"] - drop_row["mean_turnover"]) if top_row is not None else np.nan,
                }
            )
        if ls_row is not None:
            row.update(
                {
                    "longshort_AER": ls_row["AER_annualized_excess_return"],
                    "longshort_IR": ls_row["IR_information_ratio"],
                    "longshort_turnover": ls_row["mean_turnover"],
                    "longshort_drawdown": ls_row["max_drawdown"],
                }
            )
        rows.append(row)
    return pd.DataFrame(rows)


def build_locked_policy_summary(summary: pd.DataFrame, selection: pd.DataFrame) -> pd.DataFrame:
    strategy_aliases = {
        "long_only_top20": "top20",
        "long_short_top_bottom20": "long_short_top_bottom20",
    }
    rows: list[pd.DataFrame] = []
    for _, row in selection.iterrows():
        locked_strategy = str(row["strategy"])
        simulation_strategy = strategy_aliases.get(locked_strategy, locked_strategy)
        part = summary[
            summary["horizon"].astype(int).eq(int(row["horizon"]))
            & summary["strategy"].astype(str).eq(simulation_strategy)
        ].copy()
        if part.empty:
            continue
        part.insert(0, "policy", str(row["policy"]))
        part.insert(3, "locked_source_model", str(row["model_label"]))
        part.insert(5, "locked_strategy", locked_strategy)
        part.insert(6, "simulation_strategy", simulation_strategy)
        rows.append(part)
    if not rows:
        return pd.DataFrame()
    return pd.concat(rows, ignore_index=True)


def write_report(
    path: Path,
    summary: pd.DataFrame,
    comparison: pd.DataFrame,
    locked_policy: pd.DataFrame,
    selection: pd.DataFrame,
    top_k: int,
    drop_n: int,
) -> None:
    summary_cols = [
        "mode",
        "period_scope",
        "horizon",
        "strategy",
        "cost_bps",
        "window_count",
        "mean_turnover",
        "mean_net_holding_return",
        "AER_annualized_excess_return",
        "IR_information_ratio",
        "max_drawdown",
        "positive_period_rate",
    ]
    comparison_cols = [
        "period_scope",
        "horizon",
        "top_AER",
        "topdrop_AER",
        "topdrop_minus_top_AER",
        "top_turnover",
        "topdrop_turnover",
        "topdrop_turnover_reduction",
        "longshort_AER",
        "longshort_IR",
        "longshort_drawdown",
    ]
    selection_cols = ["policy", "horizon", "model_label", "strategy"]
    locked_cols = [
        "period_scope",
        "horizon",
        "locked_source_model",
        "locked_strategy",
        "simulation_strategy",
        "cost_bps",
        "window_count",
        "mean_turnover",
        "mean_net_holding_return",
        "AER_annualized_excess_return",
        "IR_information_ratio",
        "max_drawdown",
        "positive_period_rate",
    ]
    main = summary[
        (summary["mode"].eq("nonoverlap"))
        & (summary["cost_bps"].astype(float).eq(10.0))
        & (summary["period_scope"].isin(["all"]) | summary["period_scope"].str.startswith("frozen_tail"))
    ].sort_values(["period_scope", "horizon", "strategy"])
    locked_main = locked_policy[
        (locked_policy["mode"].eq("nonoverlap"))
        & (locked_policy["cost_bps"].astype(float).eq(10.0))
        & (locked_policy["period_scope"].isin(["all"]) | locked_policy["period_scope"].str.startswith("frozen_tail"))
    ].sort_values(["period_scope", "horizon"])
    lines = [
        "# P60.5 Qlib-style Investment Simulation",
        "",
        "This simulation starts from the P60.2m validation-locked model/horizon selector and evaluates Qlib-like research portfolios.",
        "",
        f"- Top-K: {top_k}",
        f"- Drop-N: {drop_n}",
        "- Main readout: nonoverlap, 10 bps transaction cost.",
        "- AER is annualized excess return approximation from net daily return; IR is annualized return divided by annualized volatility.",
        "",
        "## Locked Selection Source",
        "",
        markdown_table(selection, selection_cols),
        "",
        "## Locked Policy Summary",
        "",
        markdown_table(locked_main, locked_cols),
        "",
        "## Top / TopDrop / LongShort Comparison",
        "",
        markdown_table(comparison.sort_values(["period_scope", "horizon"]), comparison_cols),
        "",
        "## Main Summary",
        "",
        markdown_table(main, summary_cols),
        "",
        "## Interpretation",
        "",
        "- TopDrop is designed to reduce turnover relative to pure Top-K, closer to Qlib's TopKDropout idea.",
        "- Nonoverlap is conservative for h20/h30 because it avoids repeatedly counting overlapping future-return labels.",
        "- The locked policy table is the validation-locked deployment-style readout; the comparison table keeps all strategy variants for diagnosis.",
        "- Long-short is a research spread strategy; long-only and TopDrop are closer to deployable buy-list simulations.",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def write_csv(frame: pd.DataFrame, path: Path, sort_cols: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    cols = [col for col in sort_cols if col in frame.columns]
    out = frame.sort_values(cols).reset_index(drop=True) if cols else frame.copy()
    out.to_csv(path, index=False, float_format="%.12g")


def main() -> None:
    args = parse_args()
    selection = load_locked_selection(args.selection, args.policy)
    directions = build_locked_directions(selection, args.metrics_dir, args.seeds, args.split, args.frozen_tail_dates)
    events, holdings = build_events_and_holdings(directions, args.top_k, args.drop_n, args.min_assets)
    events = add_turnover(events, holdings)
    nonoverlap_events, nonoverlap_holdings = select_nonoverlap(events, holdings)
    nonoverlap_events = add_turnover(nonoverlap_events, nonoverlap_holdings)
    overlap_costs, overlap_summary = summarize(events, "overlap", args.cost_bps)
    nonoverlap_costs, nonoverlap_summary = summarize(nonoverlap_events, "nonoverlap", args.cost_bps)
    event_costs = pd.concat([overlap_costs, nonoverlap_costs], ignore_index=True)
    summary = pd.concat([overlap_summary, nonoverlap_summary], ignore_index=True)
    comparison = add_comparison(summary)
    locked_policy = build_locked_policy_summary(summary, selection)

    prefix = args.output_prefix
    write_csv(directions, args.metrics_dir / f"{prefix}_directions.csv", ["horizon", "origin_date", "symbol"])
    write_csv(events, args.metrics_dir / f"{prefix}_events.csv", ["horizon", "strategy", "origin_date"])
    write_csv(holdings, args.metrics_dir / f"{prefix}_holdings.csv", ["horizon", "strategy", "origin_date", "side", "rank"])
    write_csv(event_costs, args.metrics_dir / f"{prefix}_event_costs.csv", ["mode", "cost_bps", "horizon", "strategy", "origin_date"])
    write_csv(summary, args.metrics_dir / f"{prefix}_summary.csv", ["mode", "period_scope", "cost_bps", "horizon", "strategy"])
    write_csv(comparison, args.metrics_dir / f"{prefix}_comparison.csv", ["period_scope", "horizon"])
    write_csv(locked_policy, args.metrics_dir / f"{prefix}_locked_policy_summary.csv", ["mode", "period_scope", "cost_bps", "horizon"])
    report = args.metrics_dir / f"{prefix}_report.md"
    write_report(report, summary, comparison, locked_policy, selection, args.top_k, args.drop_n)
    print(f"wrote {report}")
    focus = summary[
        (summary["mode"].eq("nonoverlap"))
        & (summary["cost_bps"].astype(float).eq(10.0))
        & (summary["period_scope"].isin(["all"]) | summary["period_scope"].str.startswith("frozen_tail"))
    ].sort_values(["period_scope", "horizon", "strategy"])
    print(focus.to_string(index=False))


if __name__ == "__main__":
    main()
