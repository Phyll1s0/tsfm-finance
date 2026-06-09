from __future__ import annotations

import argparse
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class Comparison:
    universe: str
    metric_group: str
    baseline_path: Path
    baseline_model: str
    candidate_path: Path
    candidate_model: str


def resolve_path(path: str | Path) -> Path:
    path = Path(path)
    if path.is_absolute():
        return path
    return PROJECT_ROOT / path


def default_comparisons() -> list[Comparison]:
    metrics = PROJECT_ROOT / "results" / "metrics"
    return [
        Comparison(
            universe="personal_stocks",
            metric_group="rankic",
            baseline_path=metrics / "yfinance_personal_stock_kronos_mini_paper_daily_h12_ext_rankic.csv",
            baseline_model="NeoQuasar/Kronos-mini",
            candidate_path=metrics / "yfinance_personal_stock_finlite_paper_daily_h12_ext_rankic.csv",
            candidate_model="h12_finlite_kline_residual_ridge",
        ),
        Comparison(
            universe="personal_stocks",
            metric_group="rankic",
            baseline_path=metrics / "yfinance_personal_stock_kronos_mini_paper_daily_h12_ext_rankic.csv",
            baseline_model="NeoQuasar/Kronos-mini",
            candidate_path=metrics / "yfinance_personal_stock_finlite_paper_daily_h12_ext_rankic.csv",
            candidate_model="h12_finlite_kline_v2_ridge",
        ),
        Comparison(
            universe="personal_etfs",
            metric_group="rankic",
            baseline_path=metrics / "yfinance_personal_etf_kronos_mini_paper_daily_h12_ext_rankic.csv",
            baseline_model="NeoQuasar/Kronos-mini",
            candidate_path=metrics / "yfinance_personal_etf_finlite_paper_daily_h12_ext_rankic.csv",
            candidate_model="h12_finlite_kline_v2_ridge",
        ),
        Comparison(
            universe="personal_etfs",
            metric_group="rankic",
            baseline_path=metrics / "yfinance_personal_etf_kronos_mini_paper_daily_h12_ext_rankic.csv",
            baseline_model="NeoQuasar/Kronos-mini",
            candidate_path=metrics / "yfinance_personal_etf_finlite_paper_daily_h12_ext_rankic.csv",
            candidate_model="h12_finlite_kline_residual_ridge",
        ),
    ]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Paired robustness tests for paper-aligned h12 FinLite vs Kronos RankIC."
    )
    parser.add_argument("--bootstrap-samples", type=int, default=10000)
    parser.add_argument("--block-length", type=int, default=4)
    parser.add_argument("--hac-lag", type=int, default=2)
    parser.add_argument("--seed", type=int, default=20260530)
    parser.add_argument(
        "--output-prefix",
        default=str(PROJECT_ROOT / "results" / "metrics" / "paper_aligned_h12_finlite_vs_kronos_robustness"),
    )
    return parser.parse_args()


def hac_t_stat(values: pd.Series, lag: int) -> tuple[float, float]:
    clean = pd.to_numeric(values, errors="coerce").dropna().to_numpy(dtype=float)
    n = len(clean)
    if n < 3:
        return float("nan"), float("nan")
    lag = min(max(int(lag), 0), n - 1)
    mean = float(clean.mean())
    demeaned = clean - mean
    gamma0 = float(np.dot(demeaned, demeaned) / n)
    long_run_var = gamma0
    for k in range(1, lag + 1):
        gamma = float(np.dot(demeaned[k:], demeaned[:-k]) / n)
        weight = 1.0 - k / (lag + 1.0)
        long_run_var += 2.0 * weight * gamma
    long_run_var = max(long_run_var, 0.0)
    se = float(np.sqrt(long_run_var / n))
    if se == 0:
        return float("nan"), float("nan")
    return float(mean / se), se


def moving_block_bootstrap_ci(
    values: pd.Series,
    block_length: int,
    samples: int,
    rng: np.random.Generator,
) -> tuple[float, float]:
    clean = pd.to_numeric(values, errors="coerce").dropna().to_numpy(dtype=float)
    n = len(clean)
    if n == 0:
        return float("nan"), float("nan")
    block_length = min(max(int(block_length), 1), n)
    starts = np.arange(0, n - block_length + 1)
    blocks_needed = int(np.ceil(n / block_length))
    means = np.empty(samples, dtype=float)
    for idx in range(samples):
        sampled_starts = rng.choice(starts, size=blocks_needed, replace=True)
        boot = np.concatenate([clean[start : start + block_length] for start in sampled_starts])[:n]
        means[idx] = boot.mean()
    return float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def exact_sign_test_p_value(values: pd.Series) -> float:
    clean = pd.to_numeric(values, errors="coerce").dropna()
    clean = clean[clean != 0]
    n = len(clean)
    if n == 0:
        return float("nan")
    wins = int((clean > 0).sum())
    tail = min(wins, n - wins)
    prob = sum(math.comb(n, k) for k in range(0, tail + 1)) / (2**n)
    return float(min(1.0, 2.0 * prob))


def load_model_rankic(path: Path, model: str) -> pd.DataFrame:
    frame = pd.read_csv(path)
    frame = frame[frame["model"] == model].copy()
    if frame.empty:
        raise SystemExit(f"No rows for model {model!r} in {path}")
    required = {
        "group_value",
        "rank_ic",
        "long_short_spread",
        "directional_accuracy",
    }
    missing = required - set(frame.columns)
    if missing:
        raise SystemExit(f"{path} is missing columns: {sorted(missing)}")
    frame["group_value"] = pd.to_datetime(frame["group_value"])
    keep = [
        "group_value",
        "asset_count",
        "rank_ic",
        "long_short_spread",
        "directional_accuracy",
    ]
    return frame[keep].rename(
        columns={
            "asset_count": "asset_count",
            "rank_ic": "rank_ic",
            "long_short_spread": "long_short_spread",
            "directional_accuracy": "directional_accuracy",
        }
    )


def paired_frame(comparison: Comparison) -> pd.DataFrame:
    baseline = load_model_rankic(comparison.baseline_path, comparison.baseline_model)
    candidate = load_model_rankic(comparison.candidate_path, comparison.candidate_model)
    merged = baseline.merge(
        candidate,
        on="group_value",
        suffixes=("_baseline", "_candidate"),
        how="inner",
    ).sort_values("group_value")
    if merged.empty:
        raise SystemExit(f"No common windows for {comparison}")
    for metric in ["rank_ic", "long_short_spread", "directional_accuracy"]:
        merged[f"{metric}_diff"] = merged[f"{metric}_candidate"] - merged[f"{metric}_baseline"]
    merged["universe"] = comparison.universe
    merged["baseline_model"] = comparison.baseline_model
    merged["candidate_model"] = comparison.candidate_model
    merged["comparison"] = f"{comparison.universe}: {comparison.candidate_model} - {comparison.baseline_model}"
    return merged


def summarize_paired(
    frame: pd.DataFrame,
    rng: np.random.Generator,
    bootstrap_samples: int,
    block_length: int,
    hac_lag: int,
) -> dict[str, float | str | int]:
    row: dict[str, float | str | int] = {
        "universe": str(frame["universe"].iloc[0]),
        "comparison": str(frame["comparison"].iloc[0]),
        "baseline_model": str(frame["baseline_model"].iloc[0]),
        "candidate_model": str(frame["candidate_model"].iloc[0]),
        "common_windows": int(len(frame)),
        "mean_asset_count_baseline": float(frame["asset_count_baseline"].mean()),
        "mean_asset_count_candidate": float(frame["asset_count_candidate"].mean()),
    }
    for metric in ["rank_ic", "long_short_spread", "directional_accuracy"]:
        diff = frame[f"{metric}_diff"]
        t_stat, hac_se = hac_t_stat(diff, hac_lag)
        ci_low, ci_high = moving_block_bootstrap_ci(diff, block_length, bootstrap_samples, rng)
        row.update(
            {
                f"baseline_mean_{metric}": float(frame[f"{metric}_baseline"].mean()),
                f"candidate_mean_{metric}": float(frame[f"{metric}_candidate"].mean()),
                f"mean_diff_{metric}": float(diff.mean()),
                f"median_diff_{metric}": float(diff.median()),
                f"positive_diff_rate_{metric}": float((diff.dropna() > 0).mean()),
                f"{metric}_hac_t": t_stat,
                f"{metric}_hac_se": hac_se,
                f"{metric}_block_ci_low": ci_low,
                f"{metric}_block_ci_high": ci_high,
                f"{metric}_sign_p": exact_sign_test_p_value(diff),
            }
        )
    return row


def format_markdown_table(frame: pd.DataFrame, columns: list[str]) -> str:
    display = frame[columns].copy()

    def fmt(value) -> str:
        if pd.isna(value):
            return ""
        if isinstance(value, (float, np.floating)):
            return f"{float(value):.4f}"
        return str(value)

    display = display.map(fmt)
    widths = {
        col: max(len(col), *(len(item) for item in display[col].astype(str).tolist()))
        for col in columns
    }
    lines = [
        "| " + " | ".join(col.ljust(widths[col]) for col in columns) + " |",
        "| " + " | ".join("-" * widths[col] for col in columns) + " |",
    ]
    for _, row in display.iterrows():
        lines.append("| " + " | ".join(str(row[col]).ljust(widths[col]) for col in columns) + " |")
    return "\n".join(lines)


def main() -> None:
    args = parse_args()
    rng = np.random.default_rng(args.seed)
    comparisons = default_comparisons()
    paired_frames = [paired_frame(comparison) for comparison in comparisons]
    paired = pd.concat(paired_frames, ignore_index=True)
    summary = pd.DataFrame(
        [
            summarize_paired(
                frame,
                rng=rng,
                bootstrap_samples=args.bootstrap_samples,
                block_length=args.block_length,
                hac_lag=args.hac_lag,
            )
            for _, frame in paired.groupby("comparison", sort=False)
        ]
    )

    output_prefix = resolve_path(args.output_prefix)
    output_prefix.parent.mkdir(parents=True, exist_ok=True)
    paired_path = output_prefix.with_name(f"{output_prefix.name}_paired_rows.csv")
    summary_path = output_prefix.with_name(f"{output_prefix.name}_summary.csv")
    md_path = output_prefix.with_suffix(".md")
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
    md = [
        "# Paper-Aligned H12 Robustness",
        "",
        "Paired comparison on the same target windows. Difference = FinLite candidate - Kronos-mini baseline.",
        "",
        "Inference settings:",
        "",
        f"```text\nbootstrap_samples={args.bootstrap_samples}\nblock_length={args.block_length}\nhac_lag={args.hac_lag}\n```",
        "",
        format_markdown_table(summary, columns),
        "",
        "Interpretation note: with only 24 paired windows, bootstrap intervals are more important than point estimates. "
        "If the confidence interval crosses zero, treat the lift as promising but not yet statistically conclusive.",
        "",
    ]
    md_path.write_text("\n".join(md), encoding="utf-8")
    print(summary[columns].to_string(index=False))
    print(f"Saved paired rows: {paired_path}")
    print(f"Saved summary: {summary_path}")
    print(f"Saved report: {md_path}")


if __name__ == "__main__":
    main()
