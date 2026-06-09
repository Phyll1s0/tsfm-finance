from __future__ import annotations

import argparse
import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(PROJECT_ROOT / ".cache" / "matplotlib"))

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from train_p53_cached_horizon_adapter import CachedHorizonAdapter, TokenCacheDataset
from train_p53_learned_token_lm import resolve_device


COST_BPS = [0.0, 5.0, 10.0, 25.0]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="P53.15 trading-cost and frozen-tail audit.")
    parser.add_argument("--cache-dir", default=str(PROJECT_ROOT / "data" / "processed" / "p53_token_cache"))
    parser.add_argument("--cache-prefix", required=True)
    parser.add_argument("--checkpoint-prefixes", nargs="+", required=True)
    parser.add_argument("--output-prefix", default="p53_1000_adapted_multiseed_trading_audit")
    parser.add_argument("--split", default="test")
    parser.add_argument("--batch-size", type=int, default=2048)
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--frozen-tail-dates", type=int, default=120)
    parser.add_argument("--min-assets", type=int, default=50)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--num-workers", type=int, default=0)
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
    data = frame[columns].head(max_rows).copy() if max_rows else frame[columns].copy()
    lines = ["|" + "|".join(columns) + "|", "|" + "|".join(["---"] * len(columns)) + "|"]
    for _, row in data.iterrows():
        lines.append("|" + "|".join(fmt(row[col]) for col in columns) + "|")
    return "\n".join(lines)


def checkpoint_label(prefix: str) -> str:
    if prefix == "p53_all_a_1000_adapted_cached_horizon_adapter_cuda":
        return "seed7"
    text = prefix.replace("p53_all_a_1000_adapted_cached_horizon_adapter_", "")
    return text.replace("_cuda", "")


def build_model(checkpoint: dict[str, object], dataset: TokenCacheDataset, device: torch.device) -> CachedHorizonAdapter:
    ckpt_args = checkpoint["args"]
    if not isinstance(ckpt_args, dict):
        raise TypeError("checkpoint args must be a dict")
    s1_vocab_size = int(dataset.s1.max() + 1)
    s2_vocab_size = int(dataset.s2.max() + 1)
    model = CachedHorizonAdapter(
        s1_vocab_size=max(s1_vocab_size, 64),
        s2_vocab_size=max(s2_vocab_size, 128),
        horizon_count=len(dataset.horizons),
        d_model=int(ckpt_args.get("d_model", 96)),
        num_layers=int(ckpt_args.get("num_layers", 2)),
        num_heads=int(ckpt_args.get("num_heads", 4)),
        dropout=float(ckpt_args.get("dropout", 0.1)),
        max_context=int(ckpt_args.get("context_length", 60)),
    ).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    return model


@torch.no_grad()
def predict_checkpoint(
    checkpoint_prefix: str,
    dataset: TokenCacheDataset,
    loader: DataLoader,
    device: torch.device,
) -> np.ndarray:
    checkpoint_path = PROJECT_ROOT / "results" / "models" / f"{checkpoint_prefix}.pt"
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model = build_model(checkpoint, dataset, device)
    ckpt_args = checkpoint["args"]
    return_scale = float(ckpt_args.get("return_scale", 100.0)) if isinstance(ckpt_args, dict) else 100.0
    chunks: list[np.ndarray] = []
    for batch in loader:
        pred_scaled, _ = model(
            batch["s1"].to(device),
            batch["s2"].to(device),
            batch["stamp"].to(device),
        )
        chunks.append((pred_scaled / return_scale).detach().cpu().numpy())
    return np.concatenate(chunks, axis=0)


def base_frame(dataset: TokenCacheDataset, split: str, frozen_tail_dates: int) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    horizons = dataset.horizons.tolist()
    dates = pd.to_datetime(pd.Series(dataset.origin_date.astype(str))).sort_values().drop_duplicates()
    frozen_dates = set(dates.tail(frozen_tail_dates).dt.strftime("%Y-%m-%d"))
    for row_idx in range(len(dataset)):
        origin_date = str(dataset.origin_date[row_idx])
        for horizon_idx, horizon in enumerate(horizons):
            true_return = float(dataset.returns[row_idx, horizon_idx])
            rows.append(
                {
                    "split": split,
                    "row_idx": row_idx,
                    "symbol": str(dataset.symbol[row_idx]),
                    "origin_date": pd.Timestamp(origin_date),
                    "period": f"frozen_tail_{frozen_tail_dates}" if origin_date in frozen_dates else "dev_test",
                    "horizon": int(horizon),
                    "true_return": true_return,
                }
            )
    return pd.DataFrame(rows)


def add_prediction_columns(frame: pd.DataFrame, predictions: dict[str, np.ndarray], horizons: np.ndarray) -> pd.DataFrame:
    out = frame.copy()
    horizon_to_idx = {int(horizon): idx for idx, horizon in enumerate(horizons.tolist())}
    row_indices = out["row_idx"].to_numpy(dtype=np.int64)
    horizon_indices = out["horizon"].map(horizon_to_idx).to_numpy(dtype=np.int64)
    pred_cols: list[str] = []
    for label, pred in predictions.items():
        col = f"score_{label}"
        out[col] = pred[row_indices, horizon_indices]
        pred_cols.append(col)
    out["score_raw_mean_ensemble"] = out[pred_cols].mean(axis=1)
    rank_cols: list[str] = []
    for col in pred_cols:
        rank_col = f"{col}_date_rank"
        out[rank_col] = out.groupby(["origin_date", "horizon"], sort=False)[col].rank(method="average", pct=True) - 0.5
        rank_cols.append(rank_col)
    out["score_rank_mean_ensemble"] = out[rank_cols].mean(axis=1)
    return out


def direction_rows(scored: pd.DataFrame) -> pd.DataFrame:
    rows: list[pd.DataFrame] = []
    score_cols = [col for col in scored.columns if col.startswith("score_") and not col.endswith("_date_rank")]
    for col in score_cols:
        model_label = col.removeprefix("score_")
        part = scored[
            [
                "split",
                "symbol",
                "origin_date",
                "period",
                "horizon",
                "true_return",
                col,
            ]
        ].copy()
        part = part.rename(columns={col: "score"})
        part["model_label"] = model_label
        rows.append(part)
    out = pd.concat(rows, ignore_index=True)
    out = out.replace([np.inf, -np.inf], np.nan).dropna(subset=["score", "true_return"])
    return out


def target_end_date(origin_date: pd.Timestamp, horizon: int) -> pd.Timestamp:
    return pd.Timestamp(origin_date) + pd.offsets.BDay(int(horizon))


def append_holdings(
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
    events: list[dict[str, object]] = []
    holdings: list[dict[str, object]] = []
    for (model_label, horizon, origin_date), group in directions.groupby(["model_label", "horizon", "origin_date"], sort=True):
        clean = group.drop_duplicates("symbol", keep="last").dropna(subset=["score", "true_return"]).copy()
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
        events.append(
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
        append_holdings(holdings, top, f"long_only_top{top_k}", long_weight, "long")

        ls_long_weight = 0.5 / selected_count
        ls_short_weight = -0.5 / selected_count
        long_leg_return = float((top["true_return"] * ls_long_weight).sum())
        short_leg_return = float((bottom["true_return"] * ls_short_weight).sum())
        events.append(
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
        append_holdings(holdings, top, f"long_short_top_bottom{top_k}", ls_long_weight, "long")
        append_holdings(holdings, bottom, f"long_short_top_bottom{top_k}", ls_short_weight, "short", rank_offset=selected_count)
    return pd.DataFrame(events), pd.DataFrame(holdings)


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


def write_report(summary: pd.DataFrame, output_prefix: str, top_k: int) -> Path:
    metrics_dir = PROJECT_ROOT / "results" / "metrics"
    report_path = metrics_dir / f"{output_prefix}_report.md"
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
        (summary["mode"] == "nonoverlap")
        & (summary["period_scope"].str.startswith("frozen_tail"))
        & (summary["cost_bps"] == 10.0)
    ].sort_values(["horizon", "strategy", "model_label"])
    all_10 = summary[
        (summary["mode"] == "nonoverlap")
        & (summary["period_scope"] == "all")
        & (summary["cost_bps"] == 10.0)
    ].sort_values(["horizon", "strategy", "model_label"])
    rank_focus = summary[
        (summary["model_label"] == "rank_mean_ensemble")
        & (summary["mode"] == "nonoverlap")
        & (summary["cost_bps"] == 10.0)
        & (summary["period_scope"].isin(["all"]) | summary["period_scope"].str.startswith("frozen_tail"))
    ].sort_values(["period_scope", "horizon", "strategy"])

    lines = [
        "# P53.15 Trading Cost and Frozen-tail Audit",
        "",
        "This audit converts P53.13.7 multi-seed predictions into simple research portfolios. It is a no-lookahead historical paper-trading audit, not a live trading result.",
        "",
        f"- Top-K: {top_k}",
        "- Strategies: long-only Top-K and long/short Top-K vs Bottom-K",
        "- Costs: 0/5/10/25 bps; the main table uses 10 bps",
        "- Main readout: nonoverlap mode, which skips overlapping label windows by horizon",
        "",
        "## Rank Ensemble Focus, 10 bps, Non-overlap",
        "",
        markdown_table(rank_focus, focus_cols),
        "",
        "## Frozen Tail, 10 bps, Non-overlap",
        "",
        markdown_table(frozen_10, focus_cols),
        "",
        "## Full Test Window, 10 bps, Non-overlap",
        "",
        markdown_table(all_10, focus_cols),
        "",
        "## Interpretation",
        "",
        "- RankIC measures cross-sectional ordering; this audit asks whether the ordering survives top-k portfolio construction, turnover, costs, and frozen-tail slicing.",
        "- Nonoverlap windows are conservative for h20/h30 because they avoid repeatedly counting heavily overlapping future-return labels.",
        "- If rank_mean_ensemble has strong RankIC but weak net return in a horizon, the signal is useful for ranking research but not yet a deployment strategy.",
        "",
    ]
    report_path.write_text("\n".join(lines), encoding="utf-8")
    return report_path


def main() -> None:
    args = parse_args()
    device = resolve_device(args.device)
    dataset = TokenCacheDataset(Path(args.cache_dir) / f"{args.cache_prefix}_{args.split}.npz", context_length=60)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )
    predictions: dict[str, np.ndarray] = {}
    for prefix in args.checkpoint_prefixes:
        predictions[checkpoint_label(prefix)] = predict_checkpoint(prefix, dataset, loader, device)
    scored = add_prediction_columns(base_frame(dataset, args.split, args.frozen_tail_dates), predictions, dataset.horizons)
    directions = direction_rows(scored)
    events, holdings = build_positions(directions, args.top_k, args.min_assets)
    events = add_turnover(events, holdings)
    nonoverlap_events, nonoverlap_holdings = select_nonoverlap(events, holdings)
    nonoverlap_events = add_turnover(nonoverlap_events, nonoverlap_holdings)
    overlap_costs, overlap_summary = summarize_costed(events, mode="overlap")
    nonoverlap_costs, nonoverlap_summary = summarize_costed(nonoverlap_events, mode="nonoverlap")
    event_costs = pd.concat([overlap_costs, nonoverlap_costs], ignore_index=True)
    summary = pd.concat([overlap_summary, nonoverlap_summary], ignore_index=True)

    metrics_dir = PROJECT_ROOT / "results" / "metrics"
    output_prefix = args.output_prefix
    write_csv(directions, metrics_dir / f"{output_prefix}_directions.csv", ["model_label", "horizon", "origin_date", "symbol"])
    write_csv(events, metrics_dir / f"{output_prefix}_events.csv", ["model_label", "horizon", "strategy", "origin_date"])
    write_csv(holdings, metrics_dir / f"{output_prefix}_holdings.csv", ["model_label", "horizon", "strategy", "origin_date", "side", "rank"])
    write_csv(event_costs, metrics_dir / f"{output_prefix}_event_costs.csv", ["mode", "cost_bps", "model_label", "horizon", "strategy", "origin_date"])
    write_csv(summary, metrics_dir / f"{output_prefix}_summary.csv", ["mode", "period_scope", "cost_bps", "model_label", "horizon", "strategy"])
    report_path = write_report(summary, output_prefix, args.top_k)

    focus = summary[
        (summary["model_label"] == "rank_mean_ensemble")
        & (summary["mode"] == "nonoverlap")
        & (summary["cost_bps"] == 10.0)
        & (summary["period_scope"].isin(["all"]) | summary["period_scope"].str.startswith("frozen_tail"))
    ].sort_values(["period_scope", "horizon", "strategy"])
    print(f"device={device}")
    print(f"wrote {report_path}")
    print(focus.to_string(index=False))


if __name__ == "__main__":
    main()
