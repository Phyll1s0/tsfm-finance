from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from train_p66_reversal_residual_adapter import PROJECT_ROOT, fmt, load_directions, summarize


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build P68 asset-level selector directions.")
    parser.add_argument(
        "--directions",
        default=str(
            PROJECT_ROOT
            / "results"
            / "metrics"
            / "p64_all_a_300_h12_n24_same_window_leaderboard_directions.csv"
        ),
    )
    parser.add_argument(
        "--rule-rows",
        default=str(PROJECT_ROOT / "results" / "metrics" / "p68_reversal_regime_audit_rule_rows.csv"),
    )
    parser.add_argument("--selector-model", default="p68_validation_locked_reversal_regime_selector")
    parser.add_argument("--compare-model", action="append", default=[])
    parser.add_argument("--min-assets", type=int, default=250)
    parser.add_argument("--long-short-fraction", type=float, default=0.2)
    parser.add_argument("--output-prefix", default="p68_reversal_regime_selector")
    return parser.parse_args()


DEFAULT_COMPARE_MODELS = [
    "reversal_5",
    "reversal_40",
    "NeoQuasar/Kronos-small",
    "NeoQuasar/Kronos-base",
    "p63_kline_ridge_h12",
    "p63_dlinear_h12",
    "p63_patchtst_tiny_seed2026",
]


def load_rule_rows(path: Path) -> pd.DataFrame:
    rows = pd.read_csv(path)
    rows["target_end"] = pd.to_datetime(rows["target_end"]).dt.strftime("%Y-%m-%d")
    rows["pred_short"] = rows["pred_short"].astype(bool)
    return rows


def build_selector_directions(raw: pd.DataFrame, rule_rows: pd.DataFrame, selector_model: str) -> pd.DataFrame:
    locked = rule_rows[rule_rows["rule"] == "validation_locked_regime_rule"].copy()
    if locked.empty:
        raise RuntimeError("validation_locked_regime_rule not found in rule rows.")
    locked = locked[["target_end", "split", "selected_model"]].drop_duplicates("target_end")
    frames: list[pd.DataFrame] = []
    for row in locked.to_dict("records"):
        date = row["target_end"]
        selected_model = row["selected_model"]
        part = raw[(raw["target_end"] == date) & (raw["model"] == selected_model)].copy()
        if part.empty:
            continue
        part["source_model"] = selected_model
        part["model"] = selector_model
        part["split"] = row["split"]
        frames.append(part)
    if not frames:
        raise RuntimeError("No selector direction rows built.")
    selector = pd.concat(frames, ignore_index=True)
    return selector[
        [
            "symbol",
            "window_id",
            "context_end",
            "target_end",
            "split",
            "model",
            "source_model",
            "true_return",
            "pred_return",
        ]
    ]


def split_baselines(raw: pd.DataFrame, rule_rows: pd.DataFrame, models: list[str]) -> pd.DataFrame:
    split_by_date = (
        rule_rows[rule_rows["rule"] == "validation_locked_regime_rule"][["target_end", "split"]]
        .drop_duplicates("target_end")
        .set_index("target_end")["split"]
        .to_dict()
    )
    out = raw[raw["model"].isin(models) & raw["target_end"].isin(split_by_date)].copy()
    out["split"] = out["target_end"].map(split_by_date)
    return out


def write_report(
    path: Path,
    selector_model: str,
    compare_summary: pd.DataFrame,
    source_counts: pd.DataFrame,
) -> None:
    selector_test = compare_summary[(compare_summary["split"] == "test") & (compare_summary["model"] == selector_model)]
    rev5_test = compare_summary[(compare_summary["split"] == "test") & (compare_summary["model"] == "reversal_5")]
    rev40_test = compare_summary[(compare_summary["split"] == "test") & (compare_summary["model"] == "reversal_40")]
    selector_rankic = float(selector_test.iloc[0]["mean_rank_ic"]) if not selector_test.empty else np.nan
    rev5_rankic = float(rev5_test.iloc[0]["mean_rank_ic"]) if not rev5_test.empty else np.nan
    rev40_rankic = float(rev40_test.iloc[0]["mean_rank_ic"]) if not rev40_test.empty else np.nan
    lines = [
        "# P68 Reversal Regime Selector Directions",
        "",
        "This report converts the P68 date-level locked regime rule into asset-level directions.",
        "",
        "Locked rule source:",
        "",
        "```text",
        "if DLinear_h12 rank-corr with reversal_40 <= 0.367708:",
        "    use reversal_5",
        "else:",
        "    use reversal_40",
        "```",
        "",
        "## Test Result",
        "",
        f"- selector test RankIC: {fmt(selector_rankic)}",
        f"- delta vs reversal_5: {fmt(selector_rankic - rev5_rankic)}",
        f"- delta vs reversal_40: {fmt(selector_rankic - rev40_rankic)}",
        "",
        "## Same-Window Comparison",
        "",
        "| split | model | windows | mean RankIC | positive rate | RankIC IR | long-short | directional accuracy |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in compare_summary.sort_values(["split", "mean_rank_ic"], ascending=[True, False]).to_dict("records"):
        lines.append(
            "| {split} | {model} | {windows} | {rankic} | {pos} | {ir} | {spread} | {acc} |".format(
                split=row["split"],
                model=row["model"],
                windows=int(row["window_count"]),
                rankic=fmt(row["mean_rank_ic"]),
                pos=f"{float(row['positive_rank_ic_rate']):.2%}" if pd.notna(row["positive_rank_ic_rate"]) else "n/a",
                ir=fmt(row["rank_ic_ir"]),
                spread=fmt(row["mean_long_short_spread"]),
                acc=fmt(row["mean_directional_accuracy"]),
            )
        )
    lines.extend(
        [
            "",
            "## Source Model Counts",
            "",
            "| split | source model | windows |",
            "|---|---|---:|",
        ]
    )
    for row in source_counts.to_dict("records"):
        lines.append(f"| {row['split']} | {row['source_model']} | {int(row['window_count'])} |")
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    raw = load_directions(Path(args.directions))
    rule_rows = load_rule_rows(Path(args.rule_rows))
    selector = build_selector_directions(raw, rule_rows, args.selector_model)
    compare_models = args.compare_model or DEFAULT_COMPARE_MODELS
    baselines = split_baselines(raw, rule_rows, compare_models)
    compare = pd.concat([baselines, selector], ignore_index=True)
    compare_by_window, compare_summary = summarize(compare, args.long_short_fraction, args.min_assets)
    source_counts = (
        selector[["target_end", "split", "source_model"]]
        .drop_duplicates()
        .groupby(["split", "source_model"], as_index=False)
        .agg(window_count=("target_end", "size"))
    )

    metrics_dir = PROJECT_ROOT / "results" / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    prefix = args.output_prefix
    paths = {
        "directions": metrics_dir / f"{prefix}_directions.csv",
        "compare_by_window": metrics_dir / f"{prefix}_compare_by_window.csv",
        "compare_summary": metrics_dir / f"{prefix}_compare_summary.csv",
        "source_counts": metrics_dir / f"{prefix}_source_counts.csv",
        "report": metrics_dir / f"{prefix}_report.md",
    }
    selector.to_csv(paths["directions"], index=False)
    compare_by_window.to_csv(paths["compare_by_window"], index=False)
    compare_summary.to_csv(paths["compare_summary"], index=False)
    source_counts.to_csv(paths["source_counts"], index=False)
    write_report(paths["report"], args.selector_model, compare_summary, source_counts)
    for path in paths.values():
        print(f"wrote {path}")
    print(compare_summary.sort_values(["split", "mean_rank_ic"], ascending=[True, False]).to_string(index=False))


if __name__ == "__main__":
    main()
