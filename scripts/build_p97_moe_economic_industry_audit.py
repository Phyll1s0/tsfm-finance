from __future__ import annotations

import argparse
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
METRICS_DIR = PROJECT_ROOT / "results" / "metrics"
DEFAULT_INDUSTRY_LABELS = PROJECT_ROOT / "configs" / "p87_industry_expert_labels.csv"


DEFAULT_PATTERNS = [
    "p83_patchtst_moe_from_p60_all_a_300_h5_h20_h30_ctx60_p15s15_dm16_l1_e6_seed*_directions.csv",
    "p84_industry_patchtst_moe_from_p60_all_a_300_h5_h20_h30_ctx60_p15s15_dm16_l1_e6_*_seed*_directions.csv",
    "p85_patchtst_moe_gate_tune_all_a_300_h5_h20_h30_ctx60_p15s15_dm16_l1_e6_l1_temp0p7_bal0p02_seed*_directions.csv",
    "p87_industry_prior_moe_all_a_300_h5_h20_h30_ctx60_p15s15_dm16_l1_e6_p92_*seed*_directions.csv",
    "p87_industry_prior_moe_all_a_1000_h5_h20_h30_ctx60_p15s15_dm16_l1_e6_*p95b_scale1000*seed*_directions.csv",
    "p87_industry_prior_moe_all_a_300_h5_h20_h30_ctx60_p15s15_dm16_l1_e6_*p96_condition_adapter*seed*_directions.csv",
]

INDUSTRY_COLUMNS = ["industry_supergroup", "industry_l1", "industry_expert_name"]
CORE_COLUMNS = [
    "split",
    "symbol",
    "origin_date",
    "horizon",
    "true_return",
    "pred_score",
    "score",
    "model",
    *INDUSTRY_COLUMNS,
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="P97 audit: MoE economic simulation, turnover, drawdown, and industry exposure."
    )
    parser.add_argument("--metrics-dir", type=Path, default=METRICS_DIR)
    parser.add_argument("--patterns", nargs="+", default=DEFAULT_PATTERNS)
    parser.add_argument("--industry-labels", type=Path, default=DEFAULT_INDUSTRY_LABELS)
    parser.add_argument("--split", default="test")
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--drop-n", type=int, default=5)
    parser.add_argument("--min-assets", type=int, default=50)
    parser.add_argument("--frozen-tail-dates", type=int, default=120)
    parser.add_argument("--cost-bps", type=float, nargs="+", default=[0.0, 5.0, 10.0, 25.0])
    parser.add_argument("--build-family-ensembles", action="store_true", default=True)
    parser.add_argument("--no-family-ensembles", action="store_false", dest="build_family_ensembles")
    parser.add_argument("--output-prefix", default=str(METRICS_DIR / "p97_moe_economic_industry_audit"))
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
    use_cols = [col for col in columns if col in frame.columns]
    if not use_cols:
        return "(empty)"
    view = frame[use_cols].head(max_rows).copy() if max_rows else frame[use_cols].copy()
    lines = ["|" + "|".join(use_cols) + "|", "|" + "|".join(["---"] * len(use_cols)) + "|"]
    for _, row in view.iterrows():
        lines.append("|" + "|".join(fmt(row[col]) for col in use_cols) + "|")
    return "\n".join(lines)


def collect_files(metrics_dir: Path, patterns: list[str]) -> list[Path]:
    files: list[Path] = []
    seen: set[Path] = set()
    for pattern in patterns:
        for path in sorted(metrics_dir.glob(pattern)):
            if path not in seen:
                files.append(path)
                seen.add(path)
    return files


def parse_run(path: Path) -> dict[str, object]:
    name = path.name
    scale_match = re.search(r"_all_a_(\d+)_", name)
    seed_match = re.search(r"_seed(\d+)", name)
    if "p96_condition_adapter" in name:
        family = "P96 condition-adapter no-prior MoE"
        variant = "condition_adapter_no_prior"
    elif "p95b_scale1000" in name:
        family = "P95b scale1000 P92 condition-adapter MoE"
        variant = "condition_adapter_scale1000"
    elif "p94_seed2026_confirm" in name or "p92_supergroup_condition_adapter" in name:
        family = "P92/P94 condition-to-hidden MoE"
        variant = "condition_to_hidden_adapter"
    elif name.startswith("p85_"):
        family = "P85 selected coarse industry_l1 MoE"
        variant = "coarse_industry_l1"
    elif name.startswith("p84_"):
        family = "P84 full-condition industry-aware MoE"
        variant = "full_condition"
    elif name.startswith("p83_"):
        family = "P83 same-capacity no-condition MoE"
        variant = "no_condition"
    else:
        family = "Other MoE"
        variant = "unknown"
    return {
        "family": family,
        "variant": variant,
        "scale": scale_match.group(1) if scale_match else "unknown",
        "seed": seed_match.group(1) if seed_match else "unknown",
        "run_id": name.replace("_directions.csv", ""),
        "source_file": str(path.relative_to(PROJECT_ROOT)) if path.is_relative_to(PROJECT_ROOT) else str(path),
    }


def load_industry_labels(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame(columns=["symbol", *INDUSTRY_COLUMNS])
    labels = pd.read_csv(path)
    keep = ["symbol", *[col for col in INDUSTRY_COLUMNS if col in labels.columns]]
    labels = labels[keep].copy()
    labels["symbol"] = labels["symbol"].astype(str)
    return labels.drop_duplicates("symbol", keep="last")


def attach_industry(frame: pd.DataFrame, labels: pd.DataFrame) -> pd.DataFrame:
    if labels.empty:
        for column in INDUSTRY_COLUMNS:
            if column not in frame.columns:
                frame[column] = "unknown"
        return frame
    out = frame.merge(labels, on="symbol", how="left", suffixes=("", "_label"))
    for column in INDUSTRY_COLUMNS:
        label_col = f"{column}_label"
        if column in out.columns and label_col in out.columns:
            out[column] = out[column].where(out[column].notna() & out[column].astype(str).ne(""), out[label_col])
            out = out.drop(columns=[label_col])
        elif label_col in out.columns:
            out[column] = out[label_col]
            out = out.drop(columns=[label_col])
        elif column not in out.columns:
            out[column] = "unknown"
        out[column] = out[column].fillna("unknown").astype(str)
    return out


def add_period(frame: pd.DataFrame, frozen_tail_dates: int) -> pd.DataFrame:
    out = frame.copy()
    out["period"] = "dev_test"
    for (_, horizon), group in out.groupby(["analysis_label", "horizon"], sort=False):
        dates = pd.Series(pd.to_datetime(group["origin_date"].dropna().sort_values().unique()))
        frozen = set(dates.tail(min(frozen_tail_dates, len(dates))))
        mask = out["analysis_label"].eq(group["analysis_label"].iloc[0]) & out["horizon"].eq(horizon)
        out.loc[mask & out["origin_date"].isin(frozen), "period"] = f"frozen_tail_{min(frozen_tail_dates, len(dates))}"
    return out


def read_direction_file(path: Path, split: str, labels: pd.DataFrame, frozen_tail_dates: int) -> pd.DataFrame:
    meta = parse_run(path)
    header = pd.read_csv(path, nrows=0)
    usecols = [col for col in CORE_COLUMNS if col in header.columns]
    if "pred_score" not in usecols and "score" not in usecols:
        raise ValueError(f"{path} has neither pred_score nor score")
    frame = pd.read_csv(path, usecols=usecols)
    if "split" in frame.columns:
        frame = frame[frame["split"].astype(str).eq(split)].copy()
    if frame.empty:
        return frame
    if "pred_score" not in frame.columns:
        frame = frame.rename(columns={"score": "pred_score"})
    frame["symbol"] = frame["symbol"].astype(str)
    frame["origin_date"] = pd.to_datetime(frame["origin_date"], errors="coerce")
    frame["horizon"] = pd.to_numeric(frame["horizon"], errors="coerce")
    frame["true_return"] = pd.to_numeric(frame["true_return"], errors="coerce")
    frame["pred_score"] = pd.to_numeric(frame["pred_score"], errors="coerce")
    frame = frame.dropna(subset=["symbol", "origin_date", "horizon", "true_return", "pred_score"]).copy()
    frame["horizon"] = frame["horizon"].astype(int)
    frame = attach_industry(frame, labels)
    for key, value in meta.items():
        frame[key] = value
    frame["analysis_level"] = "single_seed"
    frame["analysis_label"] = frame["family"].astype(str) + " seed" + frame["seed"].astype(str)
    frame["score"] = frame["pred_score"].astype(float)
    rank_keys = ["analysis_label", "origin_date", "horizon"]
    frame["date_rank_score"] = frame.groupby(rank_keys, sort=False)["score"].rank(method="average", pct=True) - 0.5
    return add_period(frame, frozen_tail_dates)


def build_family_ensembles(frame: pd.DataFrame, frozen_tail_dates: int) -> pd.DataFrame:
    if frame.empty:
        return frame
    keys = ["family", "scale", "symbol", "origin_date", "horizon"]
    aggregations = {
        "true_return": ("true_return", "mean"),
        "score": ("date_rank_score", "mean"),
        "seed_count": ("seed", "nunique"),
        "variant": ("variant", "first"),
        "industry_supergroup": ("industry_supergroup", "first"),
        "industry_l1": ("industry_l1", "first"),
        "industry_expert_name": ("industry_expert_name", "first"),
    }
    out = frame.groupby(keys, as_index=False).agg(**aggregations)
    out["seed"] = "rank_mean"
    out["run_id"] = out["family"].str.replace(r"[^A-Za-z0-9]+", "_", regex=True).str.strip("_").str.lower()
    out["run_id"] = out["run_id"] + "_all_a_" + out["scale"].astype(str) + "_rank_mean_ensemble"
    out["analysis_level"] = "family_rank_mean_ensemble"
    out["analysis_label"] = out["family"].astype(str) + " scale" + out["scale"].astype(str) + " rank_mean_ensemble"
    out["source_file"] = "family_rank_mean_ensemble"
    out["split"] = "test"
    rank_keys = ["analysis_label", "origin_date", "horizon"]
    out["date_rank_score"] = out.groupby(rank_keys, sort=False)["score"].rank(method="average", pct=True) - 0.5
    return add_period(out, frozen_tail_dates)


def target_end_date(origin_date: pd.Timestamp, horizon: int) -> pd.Timestamp:
    return pd.Timestamp(origin_date) + pd.offsets.BDay(int(horizon))


def choose_topdrop(sorted_symbols: list[str], previous: set[str] | None, top_k: int, drop_n: int) -> set[str]:
    top_k = min(top_k, len(sorted_symbols))
    if previous is None:
        return set(sorted_symbols[:top_k])
    rank = {symbol: idx for idx, symbol in enumerate(sorted_symbols)}
    kept = sorted([symbol for symbol in previous if symbol in rank], key=lambda symbol: rank[symbol])[: max(top_k - drop_n, 0)]
    chosen = list(kept)
    for symbol in sorted_symbols:
        if symbol in chosen:
            continue
        chosen.append(symbol)
        if len(chosen) >= top_k:
            break
    return set(chosen[:top_k])


def append_holdings(
    rows: list[dict[str, object]],
    base: dict[str, object],
    frame: pd.DataFrame,
    weights: pd.Series,
    side: str,
    rank_offset: int = 0,
) -> None:
    for local_rank, (_, row) in enumerate(frame.iterrows(), start=1):
        symbol = str(row["symbol"])
        rows.append(
            {
                **base,
                "symbol": symbol,
                "side": side,
                "rank": int(rank_offset + local_rank),
                "weight": float(weights.loc[symbol]),
                "score": float(row["score"]),
                "true_return": float(row["true_return"]),
                "industry_supergroup": row.get("industry_supergroup", "unknown"),
                "industry_l1": row.get("industry_l1", "unknown"),
                "industry_expert_name": row.get("industry_expert_name", "unknown"),
            }
        )


def build_positions(directions: pd.DataFrame, top_k: int, drop_n: int, min_assets: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    event_rows: list[dict[str, object]] = []
    holding_rows: list[dict[str, object]] = []
    previous_topdrop: dict[tuple[str, int, str], set[str] | None] = {}
    group_cols = ["analysis_level", "analysis_label", "family", "scale", "seed", "horizon", "origin_date"]
    for key, group in directions.groupby(group_cols, sort=True):
        analysis_level, analysis_label, family, scale, seed, horizon, origin_date = key
        clean = group.drop_duplicates("symbol", keep="last").dropna(subset=["true_return", "score"]).copy()
        if len(clean) < min_assets or clean["score"].nunique(dropna=True) < 2:
            continue
        clean = clean.sort_values(["score", "symbol"], ascending=[False, True], kind="mergesort").reset_index(drop=True)
        k = min(top_k, len(clean))
        period = str(clean["period"].iloc[0])
        base = {
            "analysis_level": analysis_level,
            "analysis_label": analysis_label,
            "family": family,
            "scale": scale,
            "seed": seed,
            "horizon": int(horizon),
            "origin_date": pd.Timestamp(origin_date),
            "target_end": target_end_date(pd.Timestamp(origin_date), int(horizon)),
            "period": period,
            "asset_count": int(len(clean)),
            "gross_exposure": 1.0,
        }

        top = clean.head(k).copy()
        bottom = clean.tail(k).copy()
        top_weights = pd.Series(1.0 / k, index=top["symbol"].astype(str))
        event_rows.append(
            {
                **base,
                "strategy": f"top{top_k}",
                "selected_count": int(k),
                "gross_holding_return": float((top.set_index("symbol")["true_return"] * top_weights).sum()),
                "long_leg_return": float((top.set_index("symbol")["true_return"] * top_weights).sum()),
                "short_leg_return": 0.0,
            }
        )
        append_holdings(holding_rows, {**base, "strategy": f"top{top_k}", "selected_count": int(k)}, top, top_weights, "long")

        drop_key = (str(analysis_label), int(horizon), f"top{top_k}_drop{drop_n}")
        chosen = choose_topdrop(clean["symbol"].astype(str).tolist(), previous_topdrop.get(drop_key), k, min(drop_n, k))
        previous_topdrop[drop_key] = chosen
        topdrop = clean[clean["symbol"].isin(chosen)].copy()
        topdrop = topdrop.sort_values(["score", "symbol"], ascending=[False, True], kind="mergesort")
        topdrop_weights = pd.Series(1.0 / len(topdrop), index=topdrop["symbol"].astype(str))
        event_rows.append(
            {
                **base,
                "strategy": f"top{top_k}_drop{drop_n}",
                "selected_count": int(len(topdrop)),
                "gross_holding_return": float((topdrop.set_index("symbol")["true_return"] * topdrop_weights).sum()),
                "long_leg_return": float((topdrop.set_index("symbol")["true_return"] * topdrop_weights).sum()),
                "short_leg_return": 0.0,
            }
        )
        append_holdings(
            holding_rows,
            {**base, "strategy": f"top{top_k}_drop{drop_n}", "selected_count": int(len(topdrop))},
            topdrop,
            topdrop_weights,
            "long",
        )

        long_weights = pd.Series(0.5 / k, index=top["symbol"].astype(str))
        short_weights = pd.Series(-0.5 / k, index=bottom["symbol"].astype(str))
        long_leg = float((top.set_index("symbol")["true_return"] * long_weights).sum())
        short_leg = float((bottom.set_index("symbol")["true_return"] * short_weights).sum())
        event_rows.append(
            {
                **base,
                "strategy": f"long_short_top_bottom{top_k}",
                "selected_count": int(2 * k),
                "gross_holding_return": long_leg + short_leg,
                "long_leg_return": long_leg,
                "short_leg_return": short_leg,
            }
        )
        ls_base = {**base, "strategy": f"long_short_top_bottom{top_k}", "selected_count": int(2 * k)}
        append_holdings(holding_rows, ls_base, top, long_weights, "long")
        append_holdings(holding_rows, ls_base, bottom, short_weights, "short", rank_offset=k)
    return pd.DataFrame(event_rows), pd.DataFrame(holding_rows)


def add_turnover(events: pd.DataFrame, holdings: pd.DataFrame) -> pd.DataFrame:
    if events.empty:
        return events.assign(turnover=np.nan)
    out: list[pd.DataFrame] = []
    keys = ["analysis_label", "horizon", "strategy"]
    for key, event_group in events.groupby(keys, sort=False):
        label, horizon, strategy = key
        hold_group = holdings[
            holdings["analysis_label"].eq(label)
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
    for _, group in events.sort_values("origin_date").groupby(["analysis_label", "horizon", "strategy"], sort=False):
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
    keep = selected[["analysis_label", "horizon", "strategy", "origin_date"]].drop_duplicates()
    selected_holdings = holdings.merge(keep, on=["analysis_label", "horizon", "strategy", "origin_date"], how="inner")
    return selected, selected_holdings


def max_drawdown(log_returns: pd.Series) -> float:
    values = pd.to_numeric(log_returns, errors="coerce").fillna(0.0).to_numpy(dtype=float)
    if len(values) == 0:
        return float("nan")
    wealth = np.exp(np.cumsum(values))
    running_max = np.maximum.accumulate(wealth)
    return float((wealth / running_max - 1.0).min())


def summarize_events(events: pd.DataFrame, mode: str, cost_bps_values: list[float]) -> tuple[pd.DataFrame, pd.DataFrame]:
    costed_frames: list[pd.DataFrame] = []
    rows: list[dict[str, object]] = []
    for cost_bps in cost_bps_values:
        frame = events.copy()
        frame["mode"] = mode
        frame["cost_bps"] = float(cost_bps)
        frame["transaction_cost"] = frame["turnover"].fillna(0.0) * float(cost_bps) / 10_000.0
        frame["net_holding_return"] = frame["gross_holding_return"] - frame["transaction_cost"]
        frame["net_daily_return_approx"] = frame["net_holding_return"] / frame["horizon"].astype(float)
        frame["drawdown_log_return"] = np.where(frame["mode"].eq("overlap"), frame["net_daily_return_approx"], frame["net_holding_return"])
        costed_frames.append(frame)
        scopes = [("all", frame)]
        scopes.extend((str(period), group.copy()) for period, group in frame.groupby("period", sort=False))
        for period_scope, scope in scopes:
            for group_key, group in scope.groupby(
                ["analysis_level", "analysis_label", "family", "scale", "seed", "horizon", "strategy"], sort=False
            ):
                analysis_level, analysis_label, family, scale, seed, horizon, strategy = group_key
                group = group.sort_values("origin_date")
                daily = group["net_daily_return_approx"]
                daily_mean = float(daily.mean())
                daily_std = float(daily.std(ddof=1))
                annual_return = daily_mean * 252.0
                annual_vol = daily_std * math.sqrt(252.0) if not pd.isna(daily_std) else np.nan
                rows.append(
                    {
                        "mode": mode,
                        "period_scope": period_scope,
                        "analysis_level": analysis_level,
                        "analysis_label": analysis_label,
                        "family": family,
                        "scale": scale,
                        "seed": seed,
                        "horizon": int(horizon),
                        "strategy": strategy,
                        "cost_bps": float(cost_bps),
                        "window_count": int(len(group)),
                        "mean_asset_count": float(group["asset_count"].mean()),
                        "mean_selected_count": float(group["selected_count"].mean()),
                        "mean_turnover": float(group["turnover"].mean()),
                        "mean_gross_holding_return": float(group["gross_holding_return"].mean()),
                        "mean_net_holding_return": float(group["net_holding_return"].mean()),
                        "annualized_net_return_approx": annual_return,
                        "annualized_net_vol_approx": annual_vol,
                        "IR_information_ratio": annual_return / annual_vol if annual_vol and not pd.isna(annual_vol) else np.nan,
                        "max_drawdown_approx": max_drawdown(group["drawdown_log_return"]),
                        "positive_period_rate": float((group["net_holding_return"] > 0).mean()),
                    }
                )
    costs = pd.concat(costed_frames, ignore_index=True) if costed_frames else pd.DataFrame()
    return costs, pd.DataFrame(rows)


def daily_rankic_rows(directions: pd.DataFrame, min_assets: int) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    keys = ["analysis_level", "analysis_label", "family", "scale", "seed", "horizon", "origin_date", "period"]
    for key, group in directions.groupby(keys, sort=False):
        analysis_level, analysis_label, family, scale, seed, horizon, origin_date, period = key
        clean = group.drop_duplicates("symbol", keep="last").dropna(subset=["score", "true_return"]).copy()
        if len(clean) < min_assets or clean["score"].nunique(dropna=True) < 2 or clean["true_return"].nunique(dropna=True) < 2:
            continue
        rankic = clean["score"].rank(method="average").corr(clean["true_return"].rank(method="average"))
        if pd.isna(rankic):
            continue
        rows.append(
            {
                "analysis_level": analysis_level,
                "analysis_label": analysis_label,
                "family": family,
                "scale": scale,
                "seed": seed,
                "horizon": int(horizon),
                "origin_date": pd.Timestamp(origin_date),
                "period": period,
                "asset_count": int(len(clean)),
                "rankic": float(rankic),
            }
        )
    return pd.DataFrame(rows)


def summarize_rankic(daily: pd.DataFrame) -> pd.DataFrame:
    if daily.empty:
        return daily
    scopes = [("all", daily)]
    scopes.extend((str(period), group.copy()) for period, group in daily.groupby("period", sort=False))
    rows: list[dict[str, object]] = []
    for period_scope, scope in scopes:
        for key, group in scope.groupby(["analysis_level", "analysis_label", "family", "scale", "seed", "horizon"], sort=False):
            analysis_level, analysis_label, family, scale, seed, horizon = key
            rows.append(
                {
                    "period_scope": period_scope,
                    "analysis_level": analysis_level,
                    "analysis_label": analysis_label,
                    "family": family,
                    "scale": scale,
                    "seed": seed,
                    "horizon": int(horizon),
                    "date_count": int(group["origin_date"].nunique()),
                    "mean_asset_count": float(group["asset_count"].mean()),
                    "mean_rankic": float(group["rankic"].mean()),
                    "std_rankic": float(group["rankic"].std(ddof=1)),
                    "positive_rankic_rate": float((group["rankic"] > 0).mean()),
                }
            )
    return pd.DataFrame(rows)


def exposure_summary(holdings: pd.DataFrame, mode: str) -> pd.DataFrame:
    if holdings.empty:
        return pd.DataFrame()
    rows: list[dict[str, object]] = []
    event_cols = ["analysis_level", "analysis_label", "family", "scale", "seed", "horizon", "strategy", "origin_date", "period"]
    for column in INDUSTRY_COLUMNS:
        if column not in holdings.columns:
            continue
        frame = holdings.copy()
        frame[column] = frame[column].fillna("unknown").astype(str)
        frame["abs_weight"] = frame["weight"].abs()
        condition_weight = frame.groupby([*event_cols, column], as_index=False)["abs_weight"].sum()
        totals = condition_weight.groupby(event_cols, as_index=False)["abs_weight"].sum().rename(columns={"abs_weight": "total_abs_weight"})
        shares = condition_weight.merge(totals, on=event_cols, how="left")
        shares["share"] = shares["abs_weight"] / shares["total_abs_weight"].replace(0, np.nan)
        event_conc = (
            shares.groupby(event_cols, as_index=False)
            .agg(mean_event_hhi=("share", lambda s: float(np.square(s).sum())), event_top_share=("share", "max"))
            .dropna(subset=["event_top_share"])
        )
        top_condition = shares.sort_values("share", ascending=False).drop_duplicates(event_cols, keep="first")
        top_condition = top_condition[[*event_cols, column]].rename(columns={column: "event_top_condition"})
        event_conc = event_conc.merge(top_condition, on=event_cols, how="left")
        for key, group in event_conc.groupby(["analysis_level", "analysis_label", "family", "scale", "seed", "horizon", "strategy", "period"], sort=False):
            analysis_level, analysis_label, family, scale, seed, horizon, strategy, period = key
            top_counts = group["event_top_condition"].value_counts(normalize=True)
            mean_shares = shares[
                shares["analysis_label"].eq(analysis_label)
                & shares["horizon"].eq(horizon)
                & shares["strategy"].eq(strategy)
                & shares["period"].eq(period)
            ].groupby(column)["share"].mean()
            rows.append(
                {
                    "mode": mode,
                    "analysis_level": analysis_level,
                    "analysis_label": analysis_label,
                    "family": family,
                    "scale": scale,
                    "seed": seed,
                    "horizon": int(horizon),
                    "strategy": strategy,
                    "period_scope": period,
                    "condition_column": column,
                    "event_count": int(len(group)),
                    "mean_event_top_condition_share": float(group["event_top_share"].mean()),
                    "mean_event_hhi": float(group["mean_event_hhi"].mean()),
                    "most_frequent_top_condition": str(top_counts.index[0]) if not top_counts.empty else "unknown",
                    "most_frequent_top_condition_rate": float(top_counts.iloc[0]) if not top_counts.empty else np.nan,
                    "dominant_condition_by_mean_weight": str(mean_shares.idxmax()) if not mean_shares.empty else "unknown",
                    "dominant_condition_mean_weight": float(mean_shares.max()) if not mean_shares.empty else np.nan,
                }
            )
    return pd.DataFrame(rows)


def write_csv(frame: pd.DataFrame, path: Path, sort_cols: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    cols = [col for col in sort_cols if col in frame.columns]
    out = frame.sort_values(cols).reset_index(drop=True) if cols else frame.copy()
    out.to_csv(path, index=False, float_format="%.12g")


def write_pending_report(path: Path, files: list[Path]) -> None:
    lines = [
        "# P97 MoE Economic and Industry Exposure Audit",
        "",
        "No matching directions files were found, so this audit is pending.",
        "",
        "## Matched Files",
        "",
        *(f"- {file}" for file in files),
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def write_report(
    path: Path,
    files: list[Path],
    file_summary: pd.DataFrame,
    rankic_summary: pd.DataFrame,
    event_summary: pd.DataFrame,
    exposure: pd.DataFrame,
    top_k: int,
    drop_n: int,
) -> None:
    rank_cols = [
        "period_scope",
        "analysis_level",
        "family",
        "scale",
        "seed",
        "horizon",
        "date_count",
        "mean_rankic",
        "positive_rankic_rate",
    ]
    econ_cols = [
        "mode",
        "period_scope",
        "analysis_level",
        "family",
        "scale",
        "seed",
        "horizon",
        "strategy",
        "window_count",
        "mean_turnover",
        "mean_net_holding_return",
        "annualized_net_return_approx",
        "IR_information_ratio",
        "max_drawdown_approx",
        "positive_period_rate",
    ]
    exposure_cols = [
        "mode",
        "period_scope",
        "analysis_level",
        "family",
        "scale",
        "seed",
        "horizon",
        "strategy",
        "condition_column",
        "event_count",
        "mean_event_top_condition_share",
        "mean_event_hhi",
        "dominant_condition_by_mean_weight",
        "dominant_condition_mean_weight",
    ]
    file_cols = ["family", "scale", "seed", "row_count", "date_count", "horizons", "source_file"]
    rank_focus = rankic_summary[
        (rankic_summary["period_scope"].eq("all"))
        & (rankic_summary["analysis_level"].eq("family_rank_mean_ensemble"))
    ].sort_values(["horizon", "family", "scale"])
    if rank_focus.empty:
        rank_focus = rankic_summary[rankic_summary["period_scope"].eq("all")].sort_values(["horizon", "family", "scale", "seed"])
    econ_focus = event_summary[
        (event_summary["mode"].eq("nonoverlap"))
        & (event_summary["period_scope"].eq("all"))
        & (event_summary["cost_bps"].astype(float).eq(10.0))
        & (event_summary["analysis_level"].eq("family_rank_mean_ensemble"))
    ].sort_values(["horizon", "strategy", "family", "scale"])
    if econ_focus.empty:
        econ_focus = event_summary[
            (event_summary["mode"].eq("nonoverlap"))
            & (event_summary["period_scope"].eq("all"))
            & (event_summary["cost_bps"].astype(float).eq(10.0))
        ].sort_values(["horizon", "strategy", "family", "scale", "seed"])
    exposure_focus = exposure[
        (exposure["mode"].eq("nonoverlap"))
        & (exposure["period_scope"].str.startswith("frozen_tail") | exposure["period_scope"].eq("dev_test"))
        & (exposure["strategy"].eq(f"top{top_k}"))
        & (exposure["condition_column"].eq("industry_supergroup"))
    ].sort_values(["horizon", "family", "scale", "seed"])
    lines = [
        "# P97 MoE Economic and Industry Exposure Audit",
        "",
        "This audit checks whether Transformer-MoE improvements survive a more finance-like readout: RankIC, top-k portfolios, turnover, transaction costs, drawdown, and industry exposure.",
        "",
        f"- Top-K: {top_k}",
        f"- TopDrop: drop {drop_n}",
        "- Main economic readout: nonoverlap windows, 10 bps cost.",
        "- Industry labels are used only for exposure audit and missing-condition enrichment; they do not change saved model predictions.",
        "",
        "## Matched Direction Files",
        "",
        markdown_table(file_summary, file_cols, max_rows=30),
        "",
        "## RankIC Focus",
        "",
        markdown_table(rank_focus, rank_cols, max_rows=60),
        "",
        "## Economic Focus, Nonoverlap 10 bps",
        "",
        markdown_table(econ_focus, econ_cols, max_rows=80),
        "",
        "## Top20 Industry Exposure",
        "",
        markdown_table(exposure_focus, exposure_cols, max_rows=80),
        "",
        "## Interpretation",
        "",
        "- If P92/P94 keeps positive RankIC but has weak or high-drawdown economic simulation, the paper should present it as a forecasting benchmark improvement, not a deployable trading strategy.",
        "- If Top20 exposure is dominated by one supergroup, the MoE gain may partly be sector/theme exposure; this should be discussed instead of hidden.",
        "- P95b/P96 can reuse this exact script on SSH after their directions files land, which makes the scale and no-prior ablations directly comparable.",
        "",
        "## Raw Files",
        "",
        *(f"- {path.name}" for path in files),
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    files = collect_files(args.metrics_dir, args.patterns)
    output_prefix = Path(args.output_prefix)
    report_path = output_prefix.with_name(output_prefix.name + "_report.md")
    if not files:
        write_pending_report(report_path, files)
        print(f"wrote {report_path}")
        return

    labels = load_industry_labels(args.industry_labels)
    frames: list[pd.DataFrame] = []
    file_rows: list[dict[str, object]] = []
    for path in files:
        frame = read_direction_file(path, args.split, labels, args.frozen_tail_dates)
        if frame.empty:
            continue
        frames.append(frame)
        meta = parse_run(path)
        file_rows.append(
            {
                **meta,
                "row_count": int(len(frame)),
                "date_count": int(frame["origin_date"].nunique()),
                "horizons": ",".join(str(value) for value in sorted(frame["horizon"].unique())),
            }
        )
    if not frames:
        write_pending_report(report_path, files)
        print(f"wrote {report_path}")
        return

    single = pd.concat(frames, ignore_index=True)
    parts = [single]
    if args.build_family_ensembles:
        parts.append(build_family_ensembles(single, args.frozen_tail_dates))
    directions = pd.concat(parts, ignore_index=True)

    daily_rankic = daily_rankic_rows(directions, args.min_assets)
    rankic_summary = summarize_rankic(daily_rankic)
    events, holdings = build_positions(directions, args.top_k, args.drop_n, args.min_assets)
    events = add_turnover(events, holdings)
    nonoverlap_events, nonoverlap_holdings = select_nonoverlap(events, holdings)
    nonoverlap_events = add_turnover(nonoverlap_events, nonoverlap_holdings)
    overlap_costs, overlap_summary = summarize_events(events, "overlap", args.cost_bps)
    nonoverlap_costs, nonoverlap_summary = summarize_events(nonoverlap_events, "nonoverlap", args.cost_bps)
    event_costs = pd.concat([overlap_costs, nonoverlap_costs], ignore_index=True)
    event_summary = pd.concat([overlap_summary, nonoverlap_summary], ignore_index=True)
    exposure = pd.concat(
        [exposure_summary(holdings, "overlap"), exposure_summary(nonoverlap_holdings, "nonoverlap")],
        ignore_index=True,
    )
    file_summary = pd.DataFrame(file_rows)

    prefix = output_prefix
    write_csv(file_summary, prefix.with_name(prefix.name + "_file_summary.csv"), ["family", "scale", "seed"])
    write_csv(daily_rankic, prefix.with_name(prefix.name + "_daily_rankic.csv"), ["analysis_label", "horizon", "origin_date"])
    write_csv(rankic_summary, prefix.with_name(prefix.name + "_rankic_summary.csv"), ["period_scope", "analysis_level", "family", "scale", "seed", "horizon"])
    write_csv(event_summary, prefix.with_name(prefix.name + "_event_summary.csv"), ["mode", "period_scope", "cost_bps", "analysis_level", "family", "scale", "seed", "horizon", "strategy"])
    write_csv(exposure, prefix.with_name(prefix.name + "_exposure.csv"), ["mode", "analysis_level", "family", "scale", "seed", "horizon", "strategy", "period_scope", "condition_column"])
    write_csv(event_costs, prefix.with_name(prefix.name + "_event_costs.csv"), ["mode", "cost_bps", "analysis_label", "horizon", "strategy", "origin_date"])
    write_report(report_path, files, file_summary, rankic_summary, event_summary, exposure, args.top_k, args.drop_n)
    print(f"wrote {report_path}")
    focus = event_summary[
        (event_summary["mode"].eq("nonoverlap"))
        & (event_summary["period_scope"].eq("all"))
        & (event_summary["cost_bps"].astype(float).eq(10.0))
        & (event_summary["analysis_level"].eq("family_rank_mean_ensemble"))
    ].sort_values(["horizon", "strategy", "family", "scale"])
    print(focus.to_string(index=False))


if __name__ == "__main__":
    main()
