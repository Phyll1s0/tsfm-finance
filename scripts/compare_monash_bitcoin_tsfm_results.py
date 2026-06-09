from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def parse_run_arg(raw: str) -> tuple[str, Path]:
    if "=" not in raw:
        raise argparse.ArgumentTypeError("Run spec must look like label=path/to/summary.csv")
    label, path = raw.split("=", 1)
    label = label.strip()
    if not label:
        raise argparse.ArgumentTypeError("Run label must not be empty")
    return label, Path(path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare Monash Bitcoin benchmark summaries from FinLite and TSFM baselines."
    )
    parser.add_argument(
        "--run",
        action="append",
        type=parse_run_arg,
        required=True,
        help="Comparison input as label=summary_csv. Repeat for multiple runs.",
    )
    parser.add_argument("--benchmark-name", default="monash_bitcoin_h30_tail")
    parser.add_argument("--reference-model", default="amazon/chronos-t5-tiny")
    parser.add_argument(
        "--output-prefix",
        default=str(PROJECT_ROOT / "results" / "metrics" / "monash_bitcoin_tsfm_comparison"),
    )
    return parser.parse_args()


def resolve_path(path: Path) -> Path:
    if path.is_absolute():
        return path
    return PROJECT_ROOT / path


def format_markdown_table(frame: pd.DataFrame) -> str:
    display = frame.copy()

    def format_number(value) -> str:
        if pd.isna(value):
            return ""
        number = float(value)
        if number != 0.0 and (abs(number) >= 1_000_000 or abs(number) < 0.001):
            return f"{number:.4e}"
        return f"{number:.4f}"

    numeric_columns = [
        "mean_mae",
        "mean_rmse",
        "mean_mase",
        "mean_scaled_mae_vs_random_walk",
        "improvement_vs_random_walk_pct",
        "improvement_vs_reference_pct",
    ]
    for column in numeric_columns:
        if column in display:
            display[column] = display[column].map(format_number)
    string_frame = display.astype(str)
    columns = list(string_frame.columns)
    widths = {
        column: max(len(column), *(len(value) for value in string_frame[column].tolist()))
        for column in columns
    }
    header = "| " + " | ".join(column.ljust(widths[column]) for column in columns) + " |"
    separator = "| " + " | ".join("-" * widths[column] for column in columns) + " |"
    body = [
        "| " + " | ".join(row[column].ljust(widths[column]) for column in columns) + " |"
        for _, row in string_frame.iterrows()
    ]
    return "\n".join([header, separator, *body])


def main() -> None:
    args = parse_args()
    rows: list[pd.DataFrame] = []
    for label, raw_path in args.run:
        path = resolve_path(raw_path)
        if not path.exists():
            raise SystemExit(f"Missing summary file: {path}")
        frame = pd.read_csv(path)
        frame.insert(0, "run_label", label)
        frame.insert(0, "benchmark", args.benchmark_name)
        rows.append(frame)

    combined = pd.concat(rows, ignore_index=True)
    if "mean_scaled_mae_vs_random_walk" not in combined.columns:
        raise SystemExit("Input summaries must contain mean_scaled_mae_vs_random_walk.")

    metric_identity_cols = [
        "model",
        "mean_mae",
        "mean_rmse",
        "mean_mase",
        "mean_scaled_mae_vs_random_walk",
        "median_scaled_mae_vs_random_walk",
        "window_count",
    ]
    duplicate_mask = combined.duplicated(subset=metric_identity_cols, keep=False)
    combined.loc[duplicate_mask, "run_label"] = "SharedBaseline"
    combined = combined.drop_duplicates(subset=metric_identity_cols, keep="first").copy()

    combined["improvement_vs_random_walk_pct"] = (
        1.0 - combined["mean_scaled_mae_vs_random_walk"].astype(float)
    ) * 100.0

    reference = combined[combined["model"] == args.reference_model]
    if not reference.empty:
        ref_scaled = float(reference.iloc[0]["mean_scaled_mae_vs_random_walk"])
        ref_mae = float(reference.iloc[0]["mean_mae"])
        combined["improvement_vs_reference_pct"] = (
            1.0 - combined["mean_scaled_mae_vs_random_walk"].astype(float) / ref_scaled
        ) * 100.0
        combined["mae_improvement_vs_reference_pct"] = (
            1.0 - combined["mean_mae"].astype(float) / ref_mae
        ) * 100.0
    else:
        combined["improvement_vs_reference_pct"] = pd.NA
        combined["mae_improvement_vs_reference_pct"] = pd.NA

    combined = combined.sort_values("mean_scaled_mae_vs_random_walk").reset_index(drop=True)
    output_prefix = Path(args.output_prefix)
    if not output_prefix.is_absolute():
        output_prefix = PROJECT_ROOT / output_prefix
    output_prefix.parent.mkdir(parents=True, exist_ok=True)
    csv_path = output_prefix.with_suffix(".csv")
    md_path = output_prefix.with_suffix(".md")
    combined.to_csv(csv_path, index=False)

    md = [
        f"# {args.benchmark_name}",
        "",
        "Metric note: lower `mean_scaled_mae_vs_random_walk` is better. "
        "`improvement_vs_random_walk_pct = 1 - scaled_mae`; positive means better than random walk.",
        "",
        format_markdown_table(
            combined[
                [
                    "run_label",
                    "model",
                    "mean_mae",
                    "mean_rmse",
                    "mean_mase",
                    "mean_scaled_mae_vs_random_walk",
                    "improvement_vs_random_walk_pct",
                    "improvement_vs_reference_pct",
                    "window_count",
                ]
            ]
        ),
        "",
    ]
    md_path.write_text("\n".join(md), encoding="utf-8")
    print(combined.to_string(index=False))
    print(f"Saved comparison CSV: {csv_path}")
    print(f"Saved comparison Markdown: {md_path}")


if __name__ == "__main__":
    main()
