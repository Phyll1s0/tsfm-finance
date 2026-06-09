from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
METRICS = PROJECT_ROOT / "results" / "metrics"
COST_BPS = [0.0, 5.0, 10.0, 25.0]

BASE_CONFIGS = {
    "d16_tiny": "p60_patchtst_tiny_robust_all_a_300_h5_h20_h30_ctx60_p15s15_dm16_l1",
    "dm32": "p60_patchtst_capacity_dm32_l1_rank0_e1_all_a_300_h5_h20_h30_ctx60_p15s15",
}
FINETUNE_CONFIG = (
    "date_rank_finetune",
    "p60_patchtst_date_rank_finetune_from_random_all_a_300_h5_h20_h30_ctx60_p15s15_dm16_l1_rw0003_lr2e4",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="P60.2e PatchTST investment-style cost/turnover audit.")
    parser.add_argument("--metrics-dir", default=str(METRICS))
    parser.add_argument("--output-prefix", default="p60_patchtst_investment_audit")
    parser.add_argument("--seeds", type=int, nargs="+", default=[7, 42, 2026])
    parser.add_argument("--split", default="test")
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--min-assets", type=int, default=50)
    parser.add_argument("--frozen-tail-dates", type=int, default=120)
    parser.add_argument("--include-finetune", action="store_true", help="Include P60.2k date-rank fine-tune ensemble.")
    parser.add_argument(
        "--extra-config",
        action="append",
        default=[],
        help="Additional model config as label=prefix_stem. Can be passed multiple times.",
    )
    return parser.parse_args()


def resolve_configs(args: argparse.Namespace) -> dict[str, str]:
    configs = dict(BASE_CONFIGS)
    if args.include_finetune:
        label, prefix = FINETUNE_CONFIG
        configs[label] = prefix
    for item in args.extra_config:
        if "=" not in item:
            raise ValueError(f"--extra-config must be label=prefix, got {item!r}")
        label, prefix = item.split("=", 1)
        label = label.strip()
        prefix = prefix.strip()
        if not label or not prefix:
            raise ValueError(f"--extra-config must be label=prefix, got {item!r}")
        configs[label] = prefix
    return configs


def fmt(value: object, digits: int = 6) -> str:
    if value is None or pd.isna(value):
        return "nan"
    if isinstance(value, (float, np.floating)):
        return f"{float(value):.{digits}g}"
    return str(value)


def markdown_table(frame: pd.DataFrame, columns: list[str], max_rows: int | None = None) -> str:
    if frame.empty:
        return "(empty)"
    data = frame[columns].head(max_rows).copy() if max_rows else frame[columns].copy()
    lines = ["|" + "|".join(columns) + "|", "|" + "|".join(["---"] * len(columns)) + "|"]
    for _, row in data.iterrows():
        lines.append("|" + "|".join(fmt(row[col]) for col in columns) + "|")
    return "\n".join(lines)


def load_config_directions(metrics_dir: Path, config_label: str, prefix_stem: str, seeds: list[int], split: str) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    usecols = ["split", "symbol", "origin_date", "horizon", "true_return", "pred_score"]
    for seed in seeds:
        path = metrics_dir / f"{prefix_stem}_seed{seed}_directions.csv"
        if not path.exists():
            raise FileNotFoundError(path)
        frame = pd.read_csv(path, usecols=usecols)
        frame = frame[frame["split"].astype(str) == split].copy()
        frame.insert(0, "seed", int(seed))
        frame.insert(0, "config_label", config_label)
        frame["origin_date"] = pd.to_datetime(frame["origin_date"], errors="coerce")
        frame["horizon"] = pd.to_numeric(frame["horizon"], errors="coerce").astype(int)
        frame["true_return"] = pd.to_numeric(frame["true_return"], errors="coerce")
        frame["pred_score"] = pd.to_numeric(frame["pred_score"], errors="coerce")
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def add_period(frame: pd.DataFrame, frozen_tail_dates: int) -> pd.DataFrame:
    out = frame.copy()
    out["period"] = "dev_test"
    for (model_label, horizon), group in out.groupby(["model_label", "horizon"], sort=False):
        dates = pd.Series(group["origin_date"].dropna().sort_values().unique())
        frozen_dates = set(pd.to_datetime(dates.tail(frozen_tail_dates)))
        mask = (
            out["model_label"].eq(model_label)
            & out["horizon"].eq(horizon)
            & out["origin_date"].isin(frozen_dates)
        )
        out.loc[mask, "period"] = f"frozen_tail_{min(frozen_tail_dates, len(dates))}"
    return out


def build_rank_mean_ensemble(seed_frame: pd.DataFrame, model_label: str) -> pd.DataFrame:
    keys = ["config_label", "seed", "origin_date", "horizon"]
    ranked = seed_frame.copy()
    ranked["pred_rank_pct"] = ranked.groupby(keys, sort=False)["pred_score"].rank(method="average", pct=True) - 0.5
    ensemble = (
        ranked.groupby(["config_label", "symbol", "origin_date", "horizon"], as_index=False)
        .agg(
            true_return=("true_return", "mean"),
            score=("pred_rank_pct", "mean"),
            seed_count=("seed", "nunique"),
        )
    )
    ensemble["model_label"] = model_label
    return ensemble[["model_label", "symbol", "origin_date", "horizon", "true_return", "score", "seed_count"]]


def build_model_directions(
    metrics_dir: Path,
    configs: dict[str, str],
    seeds: list[int],
    split: str,
    frozen_tail_dates: int,
) -> pd.DataFrame:
    all_models: list[pd.DataFrame] = []
    by_config: dict[str, pd.DataFrame] = {}
    for label, prefix in configs.items():
        loaded = load_config_directions(metrics_dir, label, prefix, seeds, split)
        by_config[label] = build_rank_mean_ensemble(loaded, f"{label}_rank_mean_ensemble")
        all_models.append(by_config[label])

    if {"d16_tiny", "dm32"}.issubset(by_config):
        selector_parts = []
        selector_parts.append(by_config["d16_tiny"][by_config["d16_tiny"]["horizon"].eq(5)].copy())
        selector_parts.append(by_config["dm32"][by_config["dm32"]["horizon"].isin([20, 30])].copy())
        selector = pd.concat(selector_parts, ignore_index=True)
        selector["model_label"] = "horizon_capacity_selector"
        all_models.append(selector)

    out = pd.concat(all_models, ignore_index=True)
    out = out.replace([np.inf, -np.inf], np.nan).dropna(subset=["symbol", "origin_date", "horizon", "true_return", "score"])
    out["symbol"] = out["symbol"].astype(str)
    return add_period(out, frozen_tail_dates)


def target_end_date(origin_date: pd.Timestamp, horizon: int) -> pd.Timestamp:
    return pd.Timestamp(origin_date) + pd.offsets.BDay(int(horizon))


def append_holding_rows(
    rows: list[dict[str, object]],
    frame: pd.DataFrame,
    strategy: str,
    weight: float,
    side: str,
    rank_offset: int = 0,
) -> None:
    for local_rank, (_, row) in enumerate(frame.iterrows(), start=1):
        rows.append(
            {
                "model_label": row["model_label"],
                "horizon": int(row["horizon"]),
                "strategy": strategy,
                "origin_date": pd.Timestamp(row["origin_date"]),
                "target_end": target_end_date(pd.Timestamp(row["origin_date"]), int(row["horizon"])),
                "period": row["period"],
                "symbol": row["symbol"],
                "side": side,
                "rank": int(rank_offset + local_rank),
                "weight": float(weight),
                "score": float(row["score"]),
                "true_return": float(row["true_return"]),
            }
        )


def build_positions(directions: pd.DataFrame, top_k: int, min_assets: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    event_rows: list[dict[str, object]] = []
    holding_rows: list[dict[str, object]] = []
    for (model_label, horizon, origin_date), group in directions.groupby(["model_label", "horizon", "origin_date"], sort=True):
        clean = group.drop_duplicates("symbol", keep="last").dropna(subset=["true_return", "score"]).copy()
        if len(clean) < min_assets or clean["score"].nunique(dropna=True) < 2:
            continue
        clean = clean.sort_values(["score", "symbol"], ascending=[False, True], kind="mergesort").reset_index(drop=True)
        selected_count = min(top_k, len(clean))
        top = clean.head(selected_count).copy()
        bottom = clean.tail(selected_count).copy()
        target_end = target_end_date(pd.Timestamp(origin_date), int(horizon))
        period = str(clean["period"].iloc[0])

        long_weight = 1.0 / selected_count
        long_return = float((top["true_return"] * long_weight).sum())
        event_rows.append(
            {
                "model_label": model_label,
                "horizon": int(horizon),
                "strategy": f"long_only_top{top_k}",
                "origin_date": pd.Timestamp(origin_date),
                "target_end": target_end,
                "period": period,
                "asset_count": int(len(clean)),
                "selected_count": int(selected_count),
                "gross_exposure": 1.0,
                "gross_holding_return": long_return,
                "long_leg_return": long_return,
                "short_leg_return": 0.0,
                "top_symbols": ",".join(top["symbol"].astype(str).tolist()),
                "bottom_symbols": "",
            }
        )
        append_holding_rows(holding_rows, top, f"long_only_top{top_k}", long_weight, "long")

        ls_long_weight = 0.5 / selected_count
        ls_short_weight = -0.5 / selected_count
        long_leg_return = float((top["true_return"] * ls_long_weight).sum())
        short_leg_return = float((bottom["true_return"] * ls_short_weight).sum())
        event_rows.append(
            {
                "model_label": model_label,
                "horizon": int(horizon),
                "strategy": f"long_short_top_bottom{top_k}",
                "origin_date": pd.Timestamp(origin_date),
                "target_end": target_end,
                "period": period,
                "asset_count": int(len(clean)),
                "selected_count": int(selected_count * 2),
                "gross_exposure": 1.0,
                "gross_holding_return": long_leg_return + short_leg_return,
                "long_leg_return": long_leg_return,
                "short_leg_return": short_leg_return,
                "top_symbols": ",".join(top["symbol"].astype(str).tolist()),
                "bottom_symbols": ",".join(bottom["symbol"].astype(str).tolist()),
            }
        )
        append_holding_rows(holding_rows, top, f"long_short_top_bottom{top_k}", ls_long_weight, "long")
        append_holding_rows(
            holding_rows,
            bottom,
            f"long_short_top_bottom{top_k}",
            ls_short_weight,
            "short",
            rank_offset=selected_count,
        )
    return pd.DataFrame(event_rows), pd.DataFrame(holding_rows)


def add_turnover(events: pd.DataFrame, holdings: pd.DataFrame) -> pd.DataFrame:
    if events.empty:
        return events.assign(turnover=np.nan)
    out: list[pd.DataFrame] = []
    group_cols = ["model_label", "horizon", "strategy"]
    for key, event_group in events.groupby(group_cols, sort=False):
        mask = np.ones(len(holdings), dtype=bool)
        for col, value in zip(group_cols, key, strict=True):
            mask &= holdings[col].to_numpy() == value
        hold_group = holdings[mask].copy()
        event_group = event_group.sort_values("origin_date").copy()
        previous: pd.Series | None = None
        turnovers: dict[pd.Timestamp, float] = {}
        for origin_date in event_group["origin_date"]:
            current = hold_group[hold_group["origin_date"] == origin_date].set_index("symbol")["weight"]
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
    group_cols = ["model_label", "horizon", "strategy"]
    for _, group in events.sort_values("origin_date").groupby(group_cols, sort=False):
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


def summarize_costed(events: pd.DataFrame, mode: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    event_frames: list[pd.DataFrame] = []
    summary_rows: list[dict[str, object]] = []
    for cost_bps in COST_BPS:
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
                group = group.sort_values("origin_date")
                daily = group["net_daily_return_approx"]
                daily_mean = float(daily.mean())
                daily_std = float(daily.std(ddof=1))
                sharpe = daily_mean / daily_std * np.sqrt(252.0) if daily_std and not pd.isna(daily_std) else np.nan
                summary_rows.append(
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
                        "mean_net_daily_return": daily_mean,
                        "annualized_net_return_approx": daily_mean * 252.0,
                        "annualized_net_vol_approx": daily_std * np.sqrt(252.0) if not pd.isna(daily_std) else np.nan,
                        "net_sharpe_approx": float(sharpe) if not pd.isna(sharpe) else np.nan,
                        "max_drawdown_approx": max_drawdown(group["drawdown_log_return"]),
                        "positive_period_rate": float((group["net_holding_return"] > 0).mean()),
                    }
                )
    return pd.concat(event_frames, ignore_index=True), pd.DataFrame(summary_rows)


def write_csv(frame: pd.DataFrame, path: Path, sort_cols: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    cols = [col for col in sort_cols if col in frame.columns]
    out = frame.sort_values(cols).reset_index(drop=True) if cols else frame
    out.to_csv(path, index=False, float_format="%.12g")


def write_report(summary: pd.DataFrame, output_prefix: str, top_k: int, configs: dict[str, str]) -> Path:
    report_path = METRICS / f"{output_prefix}_report.md"
    focus_cols = [
        "mode",
        "period_scope",
        "horizon",
        "strategy",
        "model_label",
        "window_count",
        "mean_turnover",
        "mean_net_holding_return",
        "annualized_net_return_approx",
        "net_sharpe_approx",
        "max_drawdown_approx",
        "positive_period_rate",
    ]
    main = summary[
        (summary["mode"] == "nonoverlap")
        & (summary["cost_bps"] == 10.0)
        & (summary["period_scope"].isin(["all"]) | summary["period_scope"].str.startswith("frozen_tail"))
    ].sort_values(["period_scope", "horizon", "strategy", "model_label"])
    selector = main[main["model_label"].eq("horizon_capacity_selector")]
    full = main[main["period_scope"].eq("all")]
    frozen = main[main["period_scope"].str.startswith("frozen_tail")]

    lines = [
        "# P60.2e PatchTST Investment-style Audit",
        "",
        "This audit converts PatchTST same-date RankIC signals into simple historical research portfolios.",
        "",
        f"- Top-K: {top_k}",
        f"- Model configs: {', '.join(configs.keys())}.",
        "- Horizon selector is included when d16_tiny and dm32 are both available (h5=d16, h20/h30=dm32).",
        "- Strategies: long-only Top-K and long/short Top-K vs Bottom-K.",
        "- Costs: 0/5/10/25 bps; main tables use 10 bps.",
        "- Main readout: nonoverlap mode, which skips overlapping future-return label windows by horizon.",
        "",
        "## Horizon Selector Focus, 10 bps, Non-overlap",
        "",
        markdown_table(selector, focus_cols),
        "",
        "## Full Test Window, 10 bps, Non-overlap",
        "",
        markdown_table(full, focus_cols),
        "",
        "## Frozen Tail, 10 bps, Non-overlap",
        "",
        markdown_table(frozen, focus_cols),
        "",
        "## Interpretation",
        "",
        "- RankIC is an ordering metric; this table checks whether the ordering survives top-k construction, turnover, transaction costs, and frozen-tail slicing.",
        "- Nonoverlap is conservative for h20/h30 because it avoids repeatedly counting overlapping future-return labels.",
        "- A positive long/short result supports research ranking value; a weak long-only result means the score may be better at relative ordering than direct buy-list construction.",
        "",
    ]
    report_path.write_text("\n".join(lines), encoding="utf-8")
    return report_path


def main() -> None:
    args = parse_args()
    metrics_dir = Path(args.metrics_dir)
    global METRICS
    METRICS = metrics_dir
    configs = resolve_configs(args)

    directions = build_model_directions(metrics_dir, configs, args.seeds, args.split, args.frozen_tail_dates)
    events, holdings = build_positions(directions, args.top_k, args.min_assets)
    events = add_turnover(events, holdings)
    nonoverlap_events, nonoverlap_holdings = select_nonoverlap(events, holdings)
    nonoverlap_events = add_turnover(nonoverlap_events, nonoverlap_holdings)
    overlap_costs, overlap_summary = summarize_costed(events, mode="overlap")
    nonoverlap_costs, nonoverlap_summary = summarize_costed(nonoverlap_events, mode="nonoverlap")
    event_costs = pd.concat([overlap_costs, nonoverlap_costs], ignore_index=True)
    summary = pd.concat([overlap_summary, nonoverlap_summary], ignore_index=True)

    output_prefix = args.output_prefix
    write_csv(directions, metrics_dir / f"{output_prefix}_directions.csv", ["model_label", "horizon", "origin_date", "symbol"])
    write_csv(events, metrics_dir / f"{output_prefix}_events.csv", ["model_label", "horizon", "strategy", "origin_date"])
    write_csv(holdings, metrics_dir / f"{output_prefix}_holdings.csv", ["model_label", "horizon", "strategy", "origin_date", "side", "rank"])
    write_csv(event_costs, metrics_dir / f"{output_prefix}_event_costs.csv", ["mode", "cost_bps", "model_label", "horizon", "strategy", "origin_date"])
    write_csv(summary, metrics_dir / f"{output_prefix}_summary.csv", ["mode", "period_scope", "cost_bps", "model_label", "horizon", "strategy"])
    report_path = write_report(summary, output_prefix, args.top_k, configs)

    focus = summary[
        (summary["mode"] == "nonoverlap")
        & (summary["cost_bps"] == 10.0)
        & (summary["period_scope"].isin(["all"]) | summary["period_scope"].str.startswith("frozen_tail"))
    ].sort_values(["period_scope", "horizon", "strategy", "model_label"])
    print(f"wrote {report_path}")
    print(focus.to_string(index=False))


if __name__ == "__main__":
    main()
