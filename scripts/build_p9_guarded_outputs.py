from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from train_mid_horizon_residual_adaptation import safe_markdown_table
from train_p9_hierarchical_theme_adapter import evaluation_rows, retention_summary, summarize_rows
from summarize_p9_guarded_policy import component_name


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build guarded P9 model outputs from component directions and policy summary."
    )
    parser.add_argument(
        "--directions",
        nargs="+",
        default=[
            "china_personal_etf=results/metrics/p9_hierarchical_theme_adapter_personal_watchlist_etf_directions.csv",
            "us_etf=results/metrics/p9_hierarchical_theme_adapter_us_etf_us_etf_theme_directions.csv",
        ],
        help="market=path entries for P9 directions.",
    )
    parser.add_argument(
        "--policy",
        default=str(PROJECT_ROOT / "results" / "metrics" / "p9_guarded_policy_summary.csv"),
    )
    parser.add_argument("--min-assets", type=int, default=8)
    parser.add_argument("--min-theme-assets", type=int, default=2)
    parser.add_argument("--min-themes", type=int, default=4)
    parser.add_argument("--long-short-fraction", type=float, default=0.2)
    parser.add_argument(
        "--output-prefix",
        default=str(PROJECT_ROOT / "results" / "metrics" / "p9_guarded_model"),
    )
    return parser.parse_args()


def project_path(path_text: str) -> Path:
    path = Path(path_text)
    return path if path.is_absolute() else PROJECT_ROOT / path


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
    return pd.concat(frames, ignore_index=True)


def fallback_flat_model(protocol: str, horizon: int, available: set[str]) -> str | None:
    model = f"h{int(horizon)}_{protocol}_flat_kline_direct"
    return model if model in available else None


def guarded_final_model(row: pd.Series, available: set[str]) -> tuple[str, str]:
    policy = str(row["guarded_policy"])
    protocol = str(row["protocol"])
    horizon = int(row["horizon"])
    raw_model = str(row["raw_best_model"])
    theme_model = str(row["theme_best_model"])

    if policy == "theme_selection_dominant" and theme_model in available:
        return theme_model, "theme policy: use theme-level rotation."
    if policy == "blend_candidate_needs_holdout":
        flat = fallback_flat_model(protocol, horizon, available)
        if flat is not None:
            return flat, "blend was best in-sample, but guarded fallback uses flat until frozen holdout passes."
    if raw_model in available:
        return raw_model, "raw asset RankIC remains the final ranking objective."
    flat = fallback_flat_model(protocol, horizon, available)
    if flat is not None:
        return flat, "raw source missing, fallback to flat model."
    return sorted(available)[0], "fallback to first available model."


def channel_source(row: pd.Series, channel: str, available: set[str]) -> tuple[str, str]:
    if channel == "final":
        return guarded_final_model(row, available)
    column = {
        "raw": "raw_best_model",
        "neutral": "neutral_best_model",
        "theme": "theme_best_model",
    }[channel]
    model = str(row[column])
    if model in available:
        return model, f"{channel} diagnostic best component."
    final_model, reason = guarded_final_model(row, available)
    return final_model, f"{channel} source missing; {reason}"


def select_channel_rows(
    directions: pd.DataFrame,
    policy: pd.DataFrame,
    channel: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    selected_frames = []
    decision_rows = []
    for _, row in policy.iterrows():
        market = str(row["market"])
        protocol = str(row["protocol"])
        horizon = int(row["horizon"])
        scope = directions[
            (directions["market"] == market)
            & (directions["protocol"] == protocol)
            & (directions["horizon"] == horizon)
        ].copy()
        if scope.empty:
            continue
        available = set(scope["model"].dropna().astype(str).unique())
        source_model, reason = channel_source(row, channel, available)
        chosen = scope[scope["model"] == source_model].copy()
        if chosen.empty:
            continue
        guarded_name = f"h{horizon}_{protocol}_p9_guarded_{channel}"
        source_component = component_name(source_model)
        chosen["source_model"] = source_model
        chosen["source_component"] = source_component
        chosen["decision_channel"] = channel
        chosen["guarded_policy"] = row["guarded_policy"]
        chosen["selection_reason"] = reason
        chosen["model"] = guarded_name
        selected_frames.append(chosen)
        decision_rows.append(
            {
                "market": market,
                "protocol": protocol,
                "horizon": horizon,
                "decision_channel": channel,
                "guarded_model": guarded_name,
                "source_model": source_model,
                "source_component": source_component,
                "guarded_policy": row["guarded_policy"],
                "selection_reason": reason,
                "raw_rankic_from_policy": row.get("raw_rankic", np.nan),
                "neutral_rankic_from_policy": row.get("neutral_rankic", np.nan),
                "theme_selection_rankic_from_policy": row.get("theme_selection_rankic", np.nan),
            }
        )
    if not selected_frames:
        return pd.DataFrame(), pd.DataFrame(decision_rows)
    return pd.concat(selected_frames, ignore_index=True), pd.DataFrame(decision_rows)


def evaluate_by_market(
    directions: pd.DataFrame,
    min_assets: int,
    min_theme_assets: int,
    min_themes: int,
    long_short_fraction: float,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    row_frames = []
    summary_frames = []
    retention_frames = []
    for market, frame in directions.groupby("market", sort=False):
        metric_rows = evaluation_rows(frame, min_assets, min_theme_assets, min_themes, long_short_fraction)
        if metric_rows.empty:
            continue
        metric_rows.insert(0, "market", market)
        summary = summarize_rows(metric_rows.drop(columns=["market"]))
        summary.insert(0, "market", market)
        retention = retention_summary(summary.drop(columns=["market"]))
        retention.insert(0, "market", market)
        row_frames.append(metric_rows)
        summary_frames.append(summary)
        retention_frames.append(retention)
    return (
        pd.concat(row_frames, ignore_index=True) if row_frames else pd.DataFrame(),
        pd.concat(summary_frames, ignore_index=True) if summary_frames else pd.DataFrame(),
        pd.concat(retention_frames, ignore_index=True) if retention_frames else pd.DataFrame(),
    )


def markdown_focus(decisions: pd.DataFrame, retention: pd.DataFrame) -> pd.DataFrame:
    focus = decisions[decisions["decision_channel"] == "final"].copy()
    if retention.empty:
        return focus
    joined = focus.merge(
        retention,
        left_on=["market", "protocol", "horizon", "guarded_model"],
        right_on=["market", "protocol", "horizon", "model"],
        how="left",
    )
    keep = [
        "market",
        "protocol",
        "horizon",
        "guarded_policy",
        "source_component",
        "source_model",
        "raw_asset",
        "theme_neutral_asset",
        "theme_selection",
        "selection_reason",
    ]
    return joined[[col for col in keep if col in joined.columns]].sort_values(["market", "protocol", "horizon"])


def write_outputs(
    prefix: Path,
    directions: pd.DataFrame,
    decisions: pd.DataFrame,
    rows: pd.DataFrame,
    summary: pd.DataFrame,
    retention: pd.DataFrame,
) -> None:
    prefix.parent.mkdir(parents=True, exist_ok=True)
    directions_path = prefix.with_name(prefix.name + "_directions.csv")
    decisions_path = prefix.with_name(prefix.name + "_decisions.csv")
    rows_path = prefix.with_name(prefix.name + "_window_rankic.csv")
    summary_path = prefix.with_name(prefix.name + "_summary.csv")
    retention_path = prefix.with_name(prefix.name + "_retention.csv")
    report_path = prefix.with_name(prefix.name + "_report.md")

    directions.to_csv(directions_path, index=False)
    decisions.to_csv(decisions_path, index=False)
    rows.to_csv(rows_path, index=False)
    summary.to_csv(summary_path, index=False)
    retention.to_csv(retention_path, index=False)

    focus = markdown_focus(decisions, retention)
    report_lines = [
        "# P9 Guarded Model Outputs",
        "",
        "This file materializes P9 policy choices into explicit scoring channels.",
        "",
        "- `final`: guarded ranking output. It uses raw asset RankIC as the default objective, uses theme output when theme selection dominates, and refuses blend-only winners until frozen holdout validation passes.",
        "- `raw`: best raw asset ranking diagnostic channel.",
        "- `neutral`: best within-theme diagnostic channel.",
        "- `theme`: best theme-selection diagnostic channel.",
        "",
        "## Final Channel Focus",
        "",
        safe_markdown_table(focus),
        "",
        "## All Channel Decisions",
        "",
        safe_markdown_table(decisions),
        "",
        "## Guarded Retention Summary",
        "",
        safe_markdown_table(retention),
        "",
        "Interpretation: research ranking output only, not investment advice.",
        "",
        f"Saved directions: `{directions_path}`",
        f"Saved decisions: `{decisions_path}`",
        f"Saved window RankIC: `{rows_path}`",
        f"Saved summary: `{summary_path}`",
        f"Saved retention: `{retention_path}`",
    ]
    report_path.write_text("\n".join(report_lines) + "\n", encoding="utf-8")
    print(safe_markdown_table(focus))
    print(f"\nSaved report: {report_path}")


def main() -> None:
    args = parse_args()
    directions = read_direction_inputs(args.directions)
    policy = pd.read_csv(project_path(args.policy))
    policy["horizon"] = policy["horizon"].astype(int)
    selected = []
    decisions = []
    for channel in ["final", "raw", "neutral", "theme"]:
        channel_rows, channel_decisions = select_channel_rows(directions, policy, channel)
        selected.append(channel_rows)
        decisions.append(channel_decisions)
    selected_directions = pd.concat(selected, ignore_index=True)
    decision_frame = pd.concat(decisions, ignore_index=True)
    rows, summary, retention = evaluate_by_market(
        selected_directions,
        args.min_assets,
        args.min_theme_assets,
        args.min_themes,
        args.long_short_fraction,
    )
    write_outputs(Path(args.output_prefix), selected_directions, decision_frame, rows, summary, retention)


if __name__ == "__main__":
    main()
