from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Aggregate RankIC summary CSV files into one comparison table.")
    parser.add_argument(
        "--pattern",
        default="results/metrics/*_rankic_summary.csv",
        help="Glob pattern for summary files.",
    )
    parser.add_argument(
        "--model-prefix",
        default=None,
        help="Optional prefix filter for the model column.",
    )
    parser.add_argument(
        "--output",
        default="results/metrics/rankic_comparison.csv",
        help="Output CSV path.",
    )
    parser.add_argument("--sort-by", default="mean_rank_ic")
    parser.add_argument("--ascending", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows: list[dict] = []
    for path in sorted(Path().glob(args.pattern)):
        frame = pd.read_csv(path)
        if "model" not in frame.columns:
            continue
        model_rows = frame.copy()
        if args.model_prefix:
            model_rows = model_rows[
                model_rows["model"].astype(str).str.startswith(args.model_prefix, na=False)
            ]
        model_rows = model_rows[model_rows["mean_rank_ic"].notna()] if "mean_rank_ic" in model_rows else model_rows
        if model_rows.empty:
            continue
        for _, row in model_rows.iterrows():
            item = row.to_dict()
            item["source_file"] = str(path)
            item["run"] = path.stem.replace("_rankic_summary", "")
            rows.append(item)

    if not rows:
        raise SystemExit("No matching RankIC summary rows found.")

    output = pd.DataFrame(rows)
    if args.sort_by in output.columns:
        output = output.sort_values(args.sort_by, ascending=args.ascending)

    preferred = [
        "run",
        "model",
        "window_count",
        "valid_rank_ic_count",
        "mean_rank_ic",
        "median_rank_ic",
        "positive_rank_ic_rate",
        "rank_ic_ir",
        "mean_long_short_spread",
        "mean_directional_accuracy",
        "mean_asset_count",
        "source_file",
    ]
    cols = [col for col in preferred if col in output.columns] + [
        col for col in output.columns if col not in preferred
    ]
    output = output[cols]

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(output_path, index=False)
    print(output.to_string(index=False))
    print(f"Saved comparison: {output_path}")


if __name__ == "__main__":
    main()
