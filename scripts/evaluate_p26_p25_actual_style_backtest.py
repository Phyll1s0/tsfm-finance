from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
METRICS = PROJECT_ROOT / "results" / "metrics"

P21C_DIRECTIONS = METRICS / "p25_p21c_baseline_directions.csv"
P25_DIRECTIONS = METRICS / "p25_frozen_aware_calibration_directions.csv"

OUT_EVENTS = METRICS / "p26_p25_actual_style_backtest_events.csv"
OUT_HOLDINGS = METRICS / "p26_p25_actual_style_backtest_holdings.csv"
OUT_EVENT_COSTS = METRICS / "p26_p25_actual_style_backtest_event_costs.csv"
OUT_SUMMARY = METRICS / "p26_p25_actual_style_backtest_summary.csv"
OUT_COMPARISON = METRICS / "p26_p25_actual_style_backtest_comparison.csv"
OUT_REPORT = METRICS / "p26_p25_actual_style_backtest_report.md"

COST_BPS = [0.0, 5.0, 10.0, 25.0]
MIN_ASSETS = 12
TOP_K = 5
LONG_SHORT_FRACTION = 0.2


def write_csv(frame: pd.DataFrame, path: Path, sort_cols: list[str]) -> None:
    cols = [col for col in sort_cols if col in frame.columns]
    out = frame.sort_values(cols).reset_index(drop=True) if cols else frame.copy()
    out.to_csv(path, index=False, float_format="%.12g")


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


def load_directions(path: Path, model_label: str) -> pd.DataFrame:
    frame = pd.read_csv(path)
    required = {"symbol", "origin_date", "horizon", "period", "theme_bucket", "candidate", "true_return", "score"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"{path} is missing columns: {sorted(missing)}")

    out = frame.copy()
    out["model_label"] = model_label
    out["origin_date"] = pd.to_datetime(out["origin_date"])
    out["horizon"] = pd.to_numeric(out["horizon"], errors="coerce").astype(int)
    out["true_return"] = pd.to_numeric(out["true_return"], errors="coerce")
    out["score"] = pd.to_numeric(out["score"], errors="coerce")
    out = out.dropna(subset=["symbol", "origin_date", "horizon", "true_return", "score"])
    return out[
        [
            "model_label",
            "model",
            "symbol",
            "origin_date",
            "period",
            "horizon",
            "theme_bucket",
            "candidate",
            "true_return",
            "score",
        ]
    ]


def target_end_date(origin_date: pd.Timestamp, horizon: int) -> pd.Timestamp:
    return pd.Timestamp(origin_date) + pd.offsets.BDay(int(horizon))


def add_holding_rows(
    rows: list[dict[str, object]],
    frame: pd.DataFrame,
    weight: float,
    side: str,
    rank_offset: int = 0,
) -> None:
    for local_rank, (_, row) in enumerate(frame.iterrows(), start=1):
        rows.append(
            {
                "model_label": row["model_label"],
                "horizon": int(row["horizon"]),
                "strategy": row["strategy"],
                "origin_date": pd.Timestamp(row["origin_date"]),
                "target_end": target_end_date(pd.Timestamp(row["origin_date"]), int(row["horizon"])),
                "period": row["period"],
                "symbol": row["symbol"],
                "theme_bucket": row["theme_bucket"],
                "candidate": row["candidate"],
                "side": side,
                "rank": int(rank_offset + local_rank),
                "weight": float(weight),
                "score": float(row["score"]),
                "true_return": float(row["true_return"]),
            }
        )


def build_positions(directions: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    event_rows: list[dict[str, object]] = []
    holding_rows: list[dict[str, object]] = []
    keys = ["model_label", "horizon", "origin_date"]
    for (model_label, horizon, origin_date), group in directions.groupby(keys, sort=True):
        clean = group.drop_duplicates("symbol", keep="last").dropna(subset=["true_return", "score"]).copy()
        if len(clean) < MIN_ASSETS or clean["score"].nunique(dropna=True) < 2:
            continue
        clean = clean.sort_values(["score", "symbol"], ascending=[False, True], kind="mergesort").reset_index(drop=True)
        target_end = target_end_date(pd.Timestamp(origin_date), int(horizon))
        period = str(clean["period"].iloc[0])

        top_k = min(TOP_K, len(clean))
        long_only = clean.head(top_k).copy()
        long_only["strategy"] = "long_only_top5"
        long_weight = 1.0 / top_k
        long_return = float((long_only["true_return"] * long_weight).sum())
        event_rows.append(
            {
                "model_label": model_label,
                "horizon": int(horizon),
                "strategy": "long_only_top5",
                "origin_date": pd.Timestamp(origin_date),
                "target_end": target_end,
                "period": period,
                "asset_count": int(len(clean)),
                "selected_count": int(top_k),
                "gross_exposure": 1.0,
                "gross_holding_return": long_return,
                "long_leg_return": long_return,
                "short_leg_return": 0.0,
                "top_symbols": ",".join(long_only["symbol"].astype(str).tolist()),
                "bottom_symbols": "",
            }
        )
        add_holding_rows(holding_rows, long_only, long_weight, "long")

        side_count = max(1, int(np.floor(len(clean) * LONG_SHORT_FRACTION)))
        long_leg = clean.head(side_count).copy()
        short_leg = clean.tail(side_count).copy()
        long_leg["strategy"] = "long_short_top_bottom20"
        short_leg["strategy"] = "long_short_top_bottom20"
        ls_long_weight = 0.5 / side_count
        ls_short_weight = -0.5 / side_count
        ls_long_return = float((long_leg["true_return"] * ls_long_weight).sum())
        ls_short_return = float((short_leg["true_return"] * ls_short_weight).sum())
        event_rows.append(
            {
                "model_label": model_label,
                "horizon": int(horizon),
                "strategy": "long_short_top_bottom20",
                "origin_date": pd.Timestamp(origin_date),
                "target_end": target_end,
                "period": period,
                "asset_count": int(len(clean)),
                "selected_count": int(side_count * 2),
                "gross_exposure": 1.0,
                "gross_holding_return": ls_long_return + ls_short_return,
                "long_leg_return": ls_long_return,
                "short_leg_return": ls_short_return,
                "top_symbols": ",".join(long_leg["symbol"].astype(str).tolist()),
                "bottom_symbols": ",".join(short_leg["symbol"].astype(str).tolist()),
            }
        )
        add_holding_rows(holding_rows, long_leg, ls_long_weight, "long")
        add_holding_rows(holding_rows, short_leg, ls_short_weight, "short", rank_offset=side_count)

    return pd.DataFrame(event_rows), pd.DataFrame(holding_rows)


def add_turnover(events: pd.DataFrame, holdings: pd.DataFrame) -> pd.DataFrame:
    if events.empty:
        return events.assign(turnover=np.nan)
    out_frames: list[pd.DataFrame] = []
    group_cols = ["model_label", "horizon", "strategy"]
    for key, event_group in events.groupby(group_cols, sort=False):
        mask = np.ones(len(holdings), dtype=bool)
        for col, value in zip(group_cols, key, strict=True):
            mask &= holdings[col].to_numpy() == value
        hold_group = holdings[mask].copy()
        event_group = event_group.sort_values("origin_date").copy()
        previous: pd.Series | None = None
        turnovers: dict[pd.Timestamp, float] = {}
        for date in event_group["origin_date"]:
            current = hold_group[hold_group["origin_date"] == date].set_index("symbol")["weight"]
            if previous is None:
                turnover = float(current.abs().sum())
            else:
                aligned = pd.concat([previous.rename("prev"), current.rename("curr")], axis=1).fillna(0.0)
                turnover = float((aligned["curr"] - aligned["prev"]).abs().sum())
            turnovers[pd.Timestamp(date)] = turnover
            previous = current
        event_group["turnover"] = event_group["origin_date"].map(turnovers)
        out_frames.append(event_group)
    return pd.concat(out_frames, ignore_index=True)


def select_non_overlap(events: pd.DataFrame, holdings: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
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
    keep_keys = selected[["model_label", "horizon", "strategy", "origin_date"]].drop_duplicates()
    selected_holdings = holdings.merge(keep_keys, on=["model_label", "horizon", "strategy", "origin_date"], how="inner")
    return selected, selected_holdings


def max_drawdown(log_returns: pd.Series) -> float:
    values = pd.to_numeric(log_returns, errors="coerce").fillna(0.0).to_numpy(dtype=float)
    if len(values) == 0:
        return float("nan")
    wealth = np.exp(np.cumsum(values))
    running_max = np.maximum.accumulate(wealth)
    drawdown = wealth / running_max - 1.0
    return float(drawdown.min())


def summarize_costed_events(events: pd.DataFrame, mode: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    event_cost_frames: list[pd.DataFrame] = []
    summary_rows: list[dict[str, object]] = []
    for cost_bps in COST_BPS:
        frame = events.copy()
        frame["mode"] = mode
        frame["cost_bps"] = float(cost_bps)
        frame["transaction_cost"] = frame["turnover"].fillna(0.0) * float(cost_bps) / 10000.0
        frame["net_holding_return"] = frame["gross_holding_return"] - frame["transaction_cost"]
        frame["net_daily_return_approx"] = frame["net_holding_return"] / frame["horizon"].astype(float)
        frame["drawdown_log_return"] = np.where(
            frame["mode"].eq("overlap"),
            frame["net_daily_return_approx"],
            frame["net_holding_return"],
        )
        event_cost_frames.append(frame)

        scopes = [("all", frame)]
        scopes.extend((str(period), group.copy()) for period, group in frame.groupby("period", sort=False))
        for period_scope, scope in scopes:
            for keys, group in scope.groupby(["model_label", "horizon", "strategy"], sort=False):
                model_label, horizon, strategy = keys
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
    return pd.concat(event_cost_frames, ignore_index=True), pd.DataFrame(summary_rows)


def build_comparison(summary: pd.DataFrame) -> pd.DataFrame:
    focus = summary[summary["cost_bps"] == 10.0].copy()
    key_cols = ["mode", "period_scope", "horizon", "strategy"]
    p21 = focus[focus["model_label"] == "P21c raw rank ensemble"].copy()
    p25 = focus[focus["model_label"] == "P25 frozen-aware calibration"].copy()
    merged = p25.merge(
        p21,
        on=key_cols,
        suffixes=("_p25", "_p21c"),
        how="inner",
    )
    rows: list[dict[str, object]] = []
    for _, row in merged.iterrows():
        rows.append(
            {
                "mode": row["mode"],
                "period_scope": row["period_scope"],
                "horizon": int(row["horizon"]),
                "strategy": row["strategy"],
                "cost_bps": 10.0,
                "p25_window_count": int(row["window_count_p25"]),
                "p21c_window_count": int(row["window_count_p21c"]),
                "p25_mean_net_holding_return": float(row["mean_net_holding_return_p25"]),
                "p21c_mean_net_holding_return": float(row["mean_net_holding_return_p21c"]),
                "delta_mean_net_holding_return": float(row["mean_net_holding_return_p25"] - row["mean_net_holding_return_p21c"]),
                "p25_annualized_net_return_approx": float(row["annualized_net_return_approx_p25"]),
                "p21c_annualized_net_return_approx": float(row["annualized_net_return_approx_p21c"]),
                "delta_annualized_net_return_approx": float(row["annualized_net_return_approx_p25"] - row["annualized_net_return_approx_p21c"]),
                "p25_net_sharpe_approx": float(row["net_sharpe_approx_p25"]),
                "p21c_net_sharpe_approx": float(row["net_sharpe_approx_p21c"]),
                "delta_net_sharpe_approx": float(row["net_sharpe_approx_p25"] - row["net_sharpe_approx_p21c"]),
                "p25_max_drawdown_approx": float(row["max_drawdown_approx_p25"]),
                "p21c_max_drawdown_approx": float(row["max_drawdown_approx_p21c"]),
                "delta_max_drawdown_approx": float(row["max_drawdown_approx_p25"] - row["max_drawdown_approx_p21c"]),
            }
        )
    return pd.DataFrame(rows).sort_values(["mode", "period_scope", "horizon", "strategy"])


def write_report(summary: pd.DataFrame, comparison: pd.DataFrame) -> None:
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
    frozen_10 = summary[
        (summary["cost_bps"] == 10.0)
        & (summary["period_scope"] == "frozen")
        & (summary["mode"] == "nonoverlap")
    ].copy()
    frozen_10 = frozen_10.sort_values(["horizon", "strategy", "model_label"])

    all_10 = summary[
        (summary["cost_bps"] == 10.0)
        & (summary["period_scope"] == "all")
        & (summary["mode"] == "nonoverlap")
    ].copy()
    all_10 = all_10.sort_values(["horizon", "strategy", "model_label"])

    compare_focus = comparison[
        (comparison["mode"] == "nonoverlap")
        & (comparison["period_scope"].isin(["all", "frozen"]))
    ].copy()
    compare_cols = [
        "mode",
        "period_scope",
        "horizon",
        "strategy",
        "delta_mean_net_holding_return",
        "delta_annualized_net_return_approx",
        "delta_net_sharpe_approx",
        "delta_max_drawdown_approx",
    ]
    lines = [
        "# P26 Actual-style Walk-forward Backtest",
        "",
        "生成日期：2026-06-03",
        "",
        "## 测试标准",
        "",
        "这不是严格实盘：没有真实下单，也没有把当天信号写入日志后等待未来行情回填。它是 no-lookahead historical paper trading，用每个 origin_date 的预测分数构造组合，再用该 horizon 的真实未来收益做事后评估。",
        "",
        "为了更接近实际盘，本测试加入 long-only Top-5、Top/Bottom 多空、10 bps 交易成本、换手率、近似年化收益、近似 Sharpe、最大回撤和 frozen tail。nonoverlap 模式用 business-day horizon 粗略避免标签窗口重叠，是更保守的主读数。",
        "",
        "## Frozen Tail, 10 bps, Non-overlap",
        "",
        markdown_table(frozen_10, focus_cols),
        "",
        "## Full Window, 10 bps, Non-overlap",
        "",
        markdown_table(all_10, focus_cols),
        "",
        "## P25 - P21c Delta, 10 bps",
        "",
        markdown_table(compare_focus, compare_cols),
        "",
        "## 结论口径",
        "",
        "RankIC 是排序质量；P26 检验排序信号能不能转化成组合层面的净收益、低回撤和稳定胜率。若某个 horizon 的 RankIC 提升但 long-only/多空净收益没有提升，应解释为 calibration 改善了相对排序，但仍可能受交易成本、组合约束和主题拥挤影响。",
        "",
        "真正的实盘/模拟盘下一步需要每日自动保存无标签 prediction ledger，等未来真实收益出来后再追加评价；P26 是这套 ledger 的离线原型。",
        "",
        f"Events CSV：`{OUT_EVENTS.relative_to(PROJECT_ROOT)}`",
        f"Holdings CSV：`{OUT_HOLDINGS.relative_to(PROJECT_ROOT)}`",
        f"Event costs CSV：`{OUT_EVENT_COSTS.relative_to(PROJECT_ROOT)}`",
        f"Summary CSV：`{OUT_SUMMARY.relative_to(PROJECT_ROOT)}`",
        f"Comparison CSV：`{OUT_COMPARISON.relative_to(PROJECT_ROOT)}`",
    ]
    OUT_REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    p21c = load_directions(P21C_DIRECTIONS, "P21c raw rank ensemble")
    p25 = load_directions(P25_DIRECTIONS, "P25 frozen-aware calibration")
    directions = pd.concat([p21c, p25], ignore_index=True)

    events, holdings = build_positions(directions)
    events = add_turnover(events, holdings)
    nonoverlap_events, nonoverlap_holdings = select_non_overlap(events, holdings)
    nonoverlap_events = add_turnover(nonoverlap_events, nonoverlap_holdings)

    overlap_costs, overlap_summary = summarize_costed_events(events, mode="overlap")
    nonoverlap_costs, nonoverlap_summary = summarize_costed_events(nonoverlap_events, mode="nonoverlap")
    event_costs = pd.concat([overlap_costs, nonoverlap_costs], ignore_index=True)
    summary = pd.concat([overlap_summary, nonoverlap_summary], ignore_index=True)
    comparison = build_comparison(summary)

    OUT_EVENTS.parent.mkdir(parents=True, exist_ok=True)
    write_csv(events, OUT_EVENTS, ["model_label", "horizon", "strategy", "origin_date"])
    write_csv(holdings, OUT_HOLDINGS, ["model_label", "horizon", "strategy", "origin_date", "side", "rank", "symbol"])
    write_csv(event_costs, OUT_EVENT_COSTS, ["mode", "cost_bps", "model_label", "horizon", "strategy", "origin_date"])
    write_csv(summary, OUT_SUMMARY, ["mode", "period_scope", "cost_bps", "model_label", "horizon", "strategy"])
    write_csv(comparison, OUT_COMPARISON, ["mode", "period_scope", "horizon", "strategy"])
    write_report(summary, comparison)

    focus = summary[
        (summary["cost_bps"] == 10.0)
        & (summary["period_scope"] == "frozen")
        & (summary["mode"] == "nonoverlap")
    ].copy()
    focus = focus.sort_values(["horizon", "strategy", "model_label"])
    print("Frozen tail, 10 bps, non-overlap:")
    print(
        focus[
            [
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
        ].to_string(index=False)
    )
    print(f"\nSaved report: {OUT_REPORT}")


if __name__ == "__main__":
    main()
