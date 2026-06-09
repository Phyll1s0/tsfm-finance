from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from compare_paper_aligned_h12_robustness import (
    Comparison,
    format_markdown_table,
    paired_frame,
    summarize_paired,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def resolve_path(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else PROJECT_ROOT / path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Custom paired robustness tests for horizon-specific RankIC comparisons."
    )
    parser.add_argument("--baseline-stock-rankic", required=True)
    parser.add_argument("--baseline-etf-rankic", required=True)
    parser.add_argument("--baseline-model", required=True)
    parser.add_argument("--candidate-stock-rankic", required=True)
    parser.add_argument("--candidate-etf-rankic", required=True)
    parser.add_argument("--stock-candidate-models", nargs="+", required=True)
    parser.add_argument("--etf-candidate-models", nargs="+", required=True)
    parser.add_argument("--bootstrap-samples", type=int, default=10000)
    parser.add_argument("--block-length", type=int, default=4)
    parser.add_argument("--hac-lag", type=int, default=2)
    parser.add_argument("--seed", type=int, default=20260531)
    parser.add_argument(
        "--output-prefix",
        required=True,
        help="Output path without extension, relative to project root unless absolute.",
    )
    return parser.parse_args()


def build_comparisons(args: argparse.Namespace) -> list[Comparison]:
    baseline_stock = resolve_path(args.baseline_stock_rankic)
    baseline_etf = resolve_path(args.baseline_etf_rankic)
    candidate_stock = resolve_path(args.candidate_stock_rankic)
    candidate_etf = resolve_path(args.candidate_etf_rankic)

    comparisons: list[Comparison] = []
    for model in args.stock_candidate_models:
        comparisons.append(
            Comparison(
                universe="personal_stocks",
                metric_group="rankic",
                baseline_path=baseline_stock,
                baseline_model=args.baseline_model,
                candidate_path=candidate_stock,
                candidate_model=model,
            )
        )
    for model in args.etf_candidate_models:
        comparisons.append(
            Comparison(
                universe="personal_etfs",
                metric_group="rankic",
                baseline_path=baseline_etf,
                baseline_model=args.baseline_model,
                candidate_path=candidate_etf,
                candidate_model=model,
            )
        )
    return comparisons


def rng_for_comparison(seed: int, comparison_name: str) -> np.random.Generator:
    digest = hashlib.blake2b(
        comparison_name.encode("utf-8"),
        digest_size=8,
        person=b"h12rank",
    ).digest()
    offset = int.from_bytes(digest, byteorder="little", signed=False)
    return np.random.default_rng((int(seed) + offset) % (2**32))


def main() -> None:
    args = parse_args()
    comparisons = build_comparisons(args)
    paired_frames = [paired_frame(comparison) for comparison in comparisons]
    paired = pd.concat(paired_frames, ignore_index=True)
    summary_rows = []
    for comparison_name, frame in paired.groupby("comparison", sort=False):
        summary_rows.append(
            summarize_paired(
                frame,
                rng=rng_for_comparison(args.seed, str(comparison_name)),
                bootstrap_samples=args.bootstrap_samples,
                block_length=args.block_length,
                hac_lag=args.hac_lag,
            )
        )
    summary = pd.DataFrame(summary_rows)

    output_prefix = resolve_path(args.output_prefix)
    output_prefix.parent.mkdir(parents=True, exist_ok=True)
    paired_path = output_prefix.with_name(output_prefix.name + "_paired_rows.csv")
    summary_path = output_prefix.with_name(output_prefix.name + "_summary.csv")
    markdown_path = output_prefix.with_suffix(".md")
    paired.to_csv(paired_path, index=False)
    summary.to_csv(summary_path, index=False)

    columns = [
        "universe",
        "candidate_model",
        "common_windows",
        "baseline_mean_rank_ic",
        "candidate_mean_rank_ic",
        "mean_diff_rank_ic",
        "rank_ic_hac_t",
        "rank_ic_block_ci_low",
        "rank_ic_block_ci_high",
        "positive_diff_rate_rank_ic",
        "rank_ic_sign_p",
    ]
    markdown = [
        "# Custom paired RankIC robustness",
        "",
        "Difference = candidate - baseline on exactly matched target_end windows.",
        "",
        f"- baseline model: `{args.baseline_model}`",
        f"- bootstrap samples: `{args.bootstrap_samples}`",
        f"- block length: `{args.block_length}`",
        f"- HAC lag: `{args.hac_lag}`",
        "",
        format_markdown_table(summary, columns),
        "",
        f"Saved paired rows: `{paired_path.relative_to(PROJECT_ROOT)}`",
        f"Saved summary: `{summary_path.relative_to(PROJECT_ROOT)}`",
    ]
    markdown_path.write_text("\n".join(markdown) + "\n", encoding="utf-8")

    print(summary[columns].to_string(index=False))
    print(f"Saved markdown: {markdown_path}")


if __name__ == "__main__":
    main()
