from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Summarize P9 guarded component policy from retention CSVs.")
    parser.add_argument(
        "--inputs",
        nargs="+",
        default=[
            "china_personal_etf=results/metrics/p9_hierarchical_theme_adapter_personal_watchlist_etf_retention.csv",
            "us_etf=results/metrics/p9_hierarchical_theme_adapter_us_etf_us_etf_theme_retention.csv",
        ],
    )
    parser.add_argument(
        "--output-prefix",
        default=str(PROJECT_ROOT / "results" / "metrics" / "p9_guarded_policy_summary"),
    )
    return parser.parse_args()


def read_inputs(items: list[str]) -> pd.DataFrame:
    frames = []
    for item in items:
        if "=" not in item:
            raise ValueError(f"input must be market=path: {item}")
        market, path_text = item.split("=", 1)
        path = Path(path_text)
        if not path.is_absolute():
            path = PROJECT_ROOT / path
        frame = pd.read_csv(path)
        frame["market"] = market
        frame["source_path"] = str(path)
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def component_name(model: str) -> str:
    if "flat_kline_direct" in model:
        return "flat"
    if "theme_from_flat" in model:
        return "theme"
    if "within_only" in model:
        return "within"
    if "hierarchical" in model:
        return "blend"
    return "other"


def best_row(frame: pd.DataFrame, metric: str) -> pd.Series:
    clean = frame.dropna(subset=[metric]).copy()
    if clean.empty:
        return pd.Series(dtype=object)
    return clean.sort_values(metric, ascending=False).iloc[0]


def policy_label(raw_component: str, neutral_component: str, theme_component: str) -> str:
    if raw_component == "theme" and theme_component == "theme":
        return "theme_selection_dominant"
    if raw_component == "within" or neutral_component == "within":
        return "within_theme_useful"
    if raw_component == "flat" and neutral_component in {"flat", "within"}:
        return "flat_or_within_guarded"
    if raw_component == "blend":
        return "blend_candidate_needs_holdout"
    return "mixed"


def summarize(data: pd.DataFrame) -> pd.DataFrame:
    data = data.copy()
    data["component"] = data["model"].map(component_name)
    rows = []
    for (market, protocol, horizon), frame in data.groupby(["market", "protocol", "horizon"], sort=False):
        raw = best_row(frame, "raw_asset")
        neutral = best_row(frame, "theme_neutral_asset")
        theme = best_row(frame, "theme_selection")
        if raw.empty:
            continue
        raw_component = str(raw["component"])
        neutral_component = str(neutral.get("component", ""))
        theme_component = str(theme.get("component", ""))
        rows.append(
            {
                "market": market,
                "protocol": protocol,
                "horizon": int(horizon),
                "raw_best_component": raw_component,
                "raw_best_model": raw["model"],
                "raw_rankic": float(raw["raw_asset"]),
                "neutral_best_component": neutral_component,
                "neutral_best_model": neutral.get("model", ""),
                "neutral_rankic": float(neutral.get("theme_neutral_asset", np.nan)),
                "theme_best_component": theme_component,
                "theme_best_model": theme.get("model", ""),
                "theme_selection_rankic": float(theme.get("theme_selection", np.nan)),
                "guarded_policy": policy_label(raw_component, neutral_component, theme_component),
            }
        )
    return pd.DataFrame(rows).sort_values(["market", "protocol", "horizon"])


def markdown_table(frame: pd.DataFrame) -> str:
    columns = list(frame.columns)
    lines = [
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join(["---"] * len(columns)) + " |",
    ]
    for _, row in frame.iterrows():
        vals = []
        for col in columns:
            val = row[col]
            if isinstance(val, float):
                vals.append("" if np.isnan(val) else f"{val:.6g}")
            else:
                vals.append(str(val))
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines)


def main() -> None:
    args = parse_args()
    data = read_inputs(args.inputs)
    summary = summarize(data)
    output_prefix = Path(args.output_prefix)
    output_prefix.parent.mkdir(parents=True, exist_ok=True)
    csv_path = output_prefix.with_suffix(".csv")
    md_path = output_prefix.with_suffix(".md")
    summary.to_csv(csv_path, index=False)
    lines = [
        "# P9 Guarded Policy Summary",
        "",
        "The policy chooses the best observed component under raw, theme-neutral, and theme-selection objectives.",
        "It is diagnostic output, not investment advice.",
        "",
        markdown_table(summary),
        "",
        "Interpretation:",
        "",
        "- `within_theme_useful`: within-theme ranker carries useful signal.",
        "- `theme_selection_dominant`: theme-level rotation dominates the selected horizon.",
        "- `flat_or_within_guarded`: keep flat as default and use within only for neutral objective.",
        "- `blend_candidate_needs_holdout`: linear blend must pass frozen holdout before becoming final.",
        "",
    ]
    md_path.write_text("\n".join(lines), encoding="utf-8")
    print(summary.to_string(index=False))
    print(f"Saved: {csv_path}")
    print(f"Saved: {md_path}")


if __name__ == "__main__":
    main()
