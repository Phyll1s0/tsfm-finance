from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from build_p9_guarded_outputs import fallback_flat_model, project_path
from summarize_p9_guarded_policy import component_name, policy_label
from train_mid_horizon_residual_adaptation import safe_markdown_table
from train_p9_hierarchical_theme_adapter import evaluation_rows, retention_summary, summarize_rows


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="P14 frozen holdout audit: select P9 policy on development windows, evaluate once on frozen tail."
    )
    parser.add_argument(
        "--directions",
        nargs="+",
        default=[
            "china_personal_etf=results/metrics/p9_hierarchical_theme_adapter_personal_watchlist_etf_directions.csv",
            "us_etf=results/metrics/p9_hierarchical_theme_adapter_us_etf_us_etf_theme_directions.csv",
        ],
        help="market=path entries for original P9 candidate directions.",
    )
    parser.add_argument("--frozen-start", default="2025-10-01")
    parser.add_argument("--protocols", nargs="+", default=["purged_embargo"])
    parser.add_argument("--horizons", type=int, nargs="+", default=[20])
    parser.add_argument("--min-assets", type=int, default=8)
    parser.add_argument("--min-theme-assets", type=int, default=2)
    parser.add_argument("--min-themes", type=int, default=4)
    parser.add_argument("--long-short-fraction", type=float, default=0.2)
    parser.add_argument(
        "--output-prefix",
        default=str(PROJECT_ROOT / "results" / "metrics" / "p14_frozen_holdout"),
    )
    return parser.parse_args()


def read_direction_inputs(items: list[str]) -> pd.DataFrame:
    frames = []
    for item in items:
        if "=" not in item:
            raise ValueError(f"direction input must be market=path: {item}")
        market, path_text = item.split("=", 1)
        path = project_path(path_text)
        frame = pd.read_csv(path)
        frame["market"] = market
        frame["source_path"] = str(path)
        frames.append(frame)
    out = pd.concat(frames, ignore_index=True)
    out["origin_date"] = pd.to_datetime(out["origin_date"])
    return out


def is_candidate_model(model: str) -> bool:
    return (
        "flat_kline_direct" in model
        or "p9_theme_from_flat_only" in model
        or "p9_within_only" in model
        or "p9_hierarchical_theme_adapter" in model
    )


def best_row(frame: pd.DataFrame, metric: str) -> pd.Series:
    clean = frame.dropna(subset=[metric]).copy()
    if clean.empty:
        return pd.Series(dtype=object)
    return clean.sort_values(metric, ascending=False).iloc[0]


def evaluate_scope(
    directions: pd.DataFrame,
    args: argparse.Namespace,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    rows = evaluation_rows(
        directions,
        args.min_assets,
        args.min_theme_assets,
        args.min_themes,
        args.long_short_fraction,
    )
    summary = summarize_rows(rows)
    retention = retention_summary(summary)
    return rows, summary, retention


def choose_policy(dev_retention: pd.DataFrame, market: str, protocol: str, horizon: int) -> dict[str, object]:
    raw = best_row(dev_retention, "raw_asset")
    neutral = best_row(dev_retention, "theme_neutral_asset")
    theme = best_row(dev_retention, "theme_selection")
    if raw.empty:
        return {}
    raw_component = component_name(str(raw["model"]))
    neutral_component = component_name(str(neutral.get("model", "")))
    theme_component = component_name(str(theme.get("model", "")))
    policy = policy_label(raw_component, neutral_component, theme_component)
    available = set(dev_retention["model"].dropna().astype(str).unique())
    raw_model = str(raw["model"])
    theme_model = str(theme.get("model", ""))
    if policy == "theme_selection_dominant" and theme_model in available:
        final_model = theme_model
        reason = "development policy selected theme-level rotation."
    elif policy == "blend_candidate_needs_holdout":
        flat = fallback_flat_model(protocol, horizon, available)
        final_model = flat or raw_model
        reason = "development blend winner was guarded; final falls back to flat."
    else:
        final_model = raw_model
        reason = "development raw asset RankIC selected final output."
    return {
        "market": market,
        "protocol": protocol,
        "horizon": horizon,
        "guarded_policy": policy,
        "raw_best_model": raw_model,
        "raw_best_component": raw_component,
        "raw_rankic_dev": float(raw.get("raw_asset", np.nan)),
        "neutral_best_model": str(neutral.get("model", "")),
        "neutral_best_component": neutral_component,
        "neutral_rankic_dev": float(neutral.get("theme_neutral_asset", np.nan)),
        "theme_best_model": theme_model,
        "theme_best_component": theme_component,
        "theme_selection_rankic_dev": float(theme.get("theme_selection", np.nan)),
        "final_model": final_model,
        "final_component": component_name(final_model),
        "selection_reason": reason,
    }


def channel_model(decision: dict[str, object], channel: str) -> str:
    if channel == "final":
        return str(decision["final_model"])
    if channel == "raw":
        return str(decision["raw_best_model"])
    if channel == "neutral":
        return str(decision["neutral_best_model"])
    if channel == "theme":
        return str(decision["theme_best_model"])
    raise ValueError(f"unknown channel: {channel}")


def materialize_channels(
    frozen_scope: pd.DataFrame,
    decision: dict[str, object],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    frames = []
    rows = []
    market_slug = str(decision["market"]).replace("-", "_")
    for channel in ["final", "raw", "neutral", "theme"]:
        source_model = channel_model(decision, channel)
        chosen = frozen_scope[frozen_scope["model"] == source_model].copy()
        if chosen.empty:
            continue
        guarded_model = f"{market_slug}_h{int(decision['horizon'])}_{decision['protocol']}_p14_frozen_{channel}"
        chosen["source_model"] = source_model
        chosen["source_component"] = component_name(source_model)
        chosen["decision_channel"] = channel
        chosen["guarded_policy"] = decision["guarded_policy"]
        chosen["selection_reason"] = decision["selection_reason"] if channel == "final" else f"{channel} diagnostic channel."
        chosen["model"] = guarded_model
        frames.append(chosen)
        rows.append(
            {
                **decision,
                "decision_channel": channel,
                "guarded_model": guarded_model,
                "source_model": source_model,
                "source_component": component_name(source_model),
            }
        )
    return pd.concat(frames, ignore_index=True), pd.DataFrame(rows)


def summarize_selected(
    selected_retention: pd.DataFrame,
    selected_summary: pd.DataFrame,
    decisions: pd.DataFrame,
) -> pd.DataFrame:
    focus = decisions[decisions["decision_channel"] == "final"].copy()
    out = focus.merge(
        selected_retention,
        left_on=["protocol", "horizon", "guarded_model"],
        right_on=["protocol", "horizon", "model"],
        how="left",
    )
    spread = selected_summary[
        (selected_summary["metric"] == "raw_asset")
        & (selected_summary["model"].isin(focus["guarded_model"]))
    ][
        [
            "protocol",
            "horizon",
            "model",
            "window_count",
            "positive_rank_ic_rate",
            "rank_ic_ir",
            "mean_long_short_spread",
            "mean_directional_accuracy",
        ]
    ].copy()
    out = out.merge(
        spread,
        left_on=["protocol", "horizon", "guarded_model"],
        right_on=["protocol", "horizon", "model"],
        how="left",
        suffixes=("", "_summary"),
    )
    keep = [
        "market",
        "protocol",
        "horizon",
        "guarded_policy",
        "final_component",
        "final_model",
        "raw_rankic_dev",
        "neutral_rankic_dev",
        "theme_selection_rankic_dev",
        "raw_asset",
        "theme_neutral_asset",
        "theme_selection",
        "window_count",
        "positive_rank_ic_rate",
        "rank_ic_ir",
        "mean_long_short_spread",
        "selection_reason",
    ]
    return out[[col for col in keep if col in out.columns]].sort_values(["market", "protocol", "horizon"])


def write_outputs(
    prefix: Path,
    split_summary: pd.DataFrame,
    decisions: pd.DataFrame,
    dev_candidate_retention: pd.DataFrame,
    frozen_candidate_retention: pd.DataFrame,
    selected_directions: pd.DataFrame,
    selected_rows: pd.DataFrame,
    selected_summary: pd.DataFrame,
    selected_retention: pd.DataFrame,
    final_focus: pd.DataFrame,
) -> None:
    prefix.parent.mkdir(parents=True, exist_ok=True)
    split_path = prefix.with_name(prefix.name + "_split_summary.csv")
    decisions_path = prefix.with_name(prefix.name + "_decisions.csv")
    dev_retention_path = prefix.with_name(prefix.name + "_dev_candidate_retention.csv")
    frozen_retention_path = prefix.with_name(prefix.name + "_frozen_candidate_retention.csv")
    directions_path = prefix.with_name(prefix.name + "_directions.csv")
    rows_path = prefix.with_name(prefix.name + "_window_rankic.csv")
    summary_path = prefix.with_name(prefix.name + "_summary.csv")
    retention_path = prefix.with_name(prefix.name + "_retention.csv")
    focus_path = prefix.with_name(prefix.name + "_final_focus.csv")
    report_path = prefix.with_name(prefix.name + "_report.md")

    split_summary.to_csv(split_path, index=False)
    decisions.to_csv(decisions_path, index=False)
    dev_candidate_retention.to_csv(dev_retention_path, index=False)
    frozen_candidate_retention.to_csv(frozen_retention_path, index=False)
    selected_directions.to_csv(directions_path, index=False)
    selected_rows.to_csv(rows_path, index=False)
    selected_summary.to_csv(summary_path, index=False)
    selected_retention.to_csv(retention_path, index=False)
    final_focus.to_csv(focus_path, index=False)

    report_lines = [
        "# P14 Frozen Holdout Audit",
        "",
        "Development windows select the P9 guarded policy. Frozen windows are evaluated once after that decision.",
        "",
        "## Split Summary",
        "",
        safe_markdown_table(split_summary),
        "",
        "## Locked Final Decisions",
        "",
        safe_markdown_table(final_focus),
        "",
        "## All Channel Decisions",
        "",
        safe_markdown_table(decisions),
        "",
        "## Frozen Candidate Retention",
        "",
        safe_markdown_table(frozen_candidate_retention),
        "",
        "Interpretation: this is a research audit for model-selection discipline, not investment advice.",
        "",
        f"Saved split summary: `{split_path}`",
        f"Saved decisions: `{decisions_path}`",
        f"Saved selected directions: `{directions_path}`",
        f"Saved final focus: `{focus_path}`",
    ]
    report_path.write_text("\n".join(report_lines) + "\n", encoding="utf-8")
    print(safe_markdown_table(final_focus))
    print(f"\nSaved report: {report_path}")


def main() -> None:
    args = parse_args()
    frozen_start = pd.Timestamp(args.frozen_start)
    directions = read_direction_inputs(args.directions)
    directions = directions[
        directions["model"].astype(str).map(is_candidate_model)
        & directions["protocol"].isin(args.protocols)
        & directions["horizon"].isin(args.horizons)
        & (directions["split"] == "test")
    ].copy()
    if directions.empty:
        raise SystemExit("No matching candidate directions.")

    decision_frames = []
    selected_frames = []
    split_rows = []
    dev_retention_frames = []
    frozen_retention_frames = []
    for (market, protocol, horizon), scope in directions.groupby(["market", "protocol", "horizon"], sort=False):
        dev = scope[scope["origin_date"] < frozen_start].copy()
        frozen = scope[scope["origin_date"] >= frozen_start].copy()
        split_rows.append(
            {
                "market": market,
                "protocol": protocol,
                "horizon": int(horizon),
                "frozen_start": frozen_start.date().isoformat(),
                "dev_origin_start": dev["origin_date"].min().date().isoformat() if not dev.empty else "",
                "dev_origin_end": dev["origin_date"].max().date().isoformat() if not dev.empty else "",
                "frozen_origin_start": frozen["origin_date"].min().date().isoformat() if not frozen.empty else "",
                "frozen_origin_end": frozen["origin_date"].max().date().isoformat() if not frozen.empty else "",
                "dev_dates": int(dev["origin_date"].nunique()),
                "frozen_dates": int(frozen["origin_date"].nunique()),
                "assets": int(scope["symbol"].nunique()),
                "candidate_models": int(scope["model"].nunique()),
            }
        )
        if dev.empty or frozen.empty:
            continue
        _, _, dev_retention = evaluate_scope(dev, args)
        _, _, frozen_retention = evaluate_scope(frozen, args)
        dev_retention.insert(0, "market", market)
        frozen_retention.insert(0, "market", market)
        dev_retention_frames.append(dev_retention)
        frozen_retention_frames.append(frozen_retention)
        decision = choose_policy(dev_retention.drop(columns=["market"]), market, protocol, int(horizon))
        if not decision:
            continue
        selected, decision_frame = materialize_channels(frozen, decision)
        selected_frames.append(selected)
        decision_frames.append(decision_frame)

    split_summary = pd.DataFrame(split_rows)
    decisions = pd.concat(decision_frames, ignore_index=True) if decision_frames else pd.DataFrame()
    selected_directions = pd.concat(selected_frames, ignore_index=True) if selected_frames else pd.DataFrame()
    dev_candidate_retention = (
        pd.concat(dev_retention_frames, ignore_index=True) if dev_retention_frames else pd.DataFrame()
    )
    frozen_candidate_retention = (
        pd.concat(frozen_retention_frames, ignore_index=True) if frozen_retention_frames else pd.DataFrame()
    )
    if selected_directions.empty:
        raise SystemExit("No selected frozen directions.")
    selected_rows, selected_summary, selected_retention = evaluate_scope(selected_directions, args)
    final_focus = summarize_selected(selected_retention, selected_summary, decisions)
    write_outputs(
        Path(args.output_prefix),
        split_summary,
        decisions,
        dev_candidate_retention,
        frozen_candidate_retention,
        selected_directions,
        selected_rows,
        selected_summary,
        selected_retention,
        final_focus,
    )


if __name__ == "__main__":
    main()
