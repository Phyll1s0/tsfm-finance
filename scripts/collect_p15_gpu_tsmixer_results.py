from __future__ import annotations

import argparse
import glob
import re
from pathlib import Path

import pandas as pd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Collect P15 GPU TSMixer sweep summaries into one table.")
    parser.add_argument("--pattern", required=True, help="Glob pattern for train summary CSVs.")
    parser.add_argument("--output", required=True)
    parser.add_argument("--report", required=True)
    return parser.parse_args()


def parse_model_config(model: str) -> dict[str, object]:
    patterns = {
        "horizon": r"_h(\d+)_",
        "context_length": r"_ctx(\d+)_",
        "d_model": r"_dm(\d+)_",
        "num_blocks": r"_b(\d+)_",
        "seed": r"_seed(\d+)$",
    }
    out: dict[str, object] = {}
    for key, pattern in patterns.items():
        match = re.search(pattern, model)
        out[key] = int(match.group(1)) if match else None
    return out


def safe_markdown_table(frame: pd.DataFrame) -> str:
    if frame.empty:
        return "(empty)"
    columns = list(frame.columns)
    out = [
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join("---" for _ in columns) + " |",
    ]
    for _, row in frame.iterrows():
        out.append("| " + " | ".join(str(row[col]) for col in columns) + " |")
    return "\n".join(out)


def main() -> None:
    args = parse_args()
    summary_paths = sorted(glob.glob(args.pattern))
    rows: list[dict] = []
    for summary_path in summary_paths:
        path = Path(summary_path)
        if path.name.endswith("_rankic_summary.csv"):
            continue
        summary = pd.read_csv(path)
        rankic_path = path.with_name(f"{path.stem.removesuffix('_summary')}_rankic_summary.csv")
        rankic = pd.read_csv(rankic_path) if rankic_path.exists() else pd.DataFrame()
        for row in summary.to_dict("records"):
            model = str(row.get("model", ""))
            if model in {"zero_return", "train_val_mean_return"}:
                continue
            merged = {
                **parse_model_config(model),
                **row,
                "summary_file": str(path),
                "rankic_summary_file": str(rankic_path) if rankic_path.exists() else "",
            }
            if not rankic.empty:
                matched = rankic[rankic["model"].astype(str) == model]
                if not matched.empty:
                    rankic_row = matched.iloc[0].to_dict()
                    for key, value in rankic_row.items():
                        if key != "model":
                            merged[f"rankic_{key}"] = value
            rows.append(merged)

    comparison = pd.DataFrame(rows)
    if not comparison.empty:
        sort_cols = [col for col in ["horizon", "rankic_mean_rank_ic", "best_val_rank_ic"] if col in comparison.columns]
        ascending = [True, False, False][: len(sort_cols)]
        comparison = comparison.sort_values(sort_cols, ascending=ascending, na_position="last")

    output_path = Path(args.output)
    report_path = Path(args.report)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    comparison.to_csv(output_path, index=False)

    focus_cols = [
        "horizon",
        "context_length",
        "seed",
        "model",
        "mae",
        "directional_accuracy",
        "best_epoch",
        "best_val_rank_ic",
        "rankic_mean_rank_ic",
        "rankic_positive_rank_ic_rate",
        "rankic_mean_long_short_spread",
        "device",
        "cuda_name",
        "amp",
    ]
    focus_cols = [col for col in focus_cols if col in comparison.columns]
    report_lines = [
        "# P15 GPU TSMixer Sweep Results",
        "",
        f"summary_pattern: `{args.pattern}`",
        f"saved_comparison: `{output_path}`",
        "",
        "## Focus",
        "",
        safe_markdown_table(comparison[focus_cols].head(30) if focus_cols else comparison.head(30)),
        "",
    ]
    report_path.write_text("\n".join(report_lines), encoding="utf-8")
    print(f"Saved comparison: {output_path}")
    print(f"Saved report: {report_path}")
    if comparison.empty:
        print("No matching model rows found.")
    else:
        print(comparison[focus_cols].head(12).to_string(index=False))


if __name__ == "__main__":
    main()
