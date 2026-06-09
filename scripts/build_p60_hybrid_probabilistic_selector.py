from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
METRICS = PROJECT_ROOT / "results" / "metrics"

NATIVE_RUNS = {
    "native_w5": "p60_patchtst_native_quantile_smoke_all_a_300_h5_h20_h30_ctx60_p15s15_dm16_l1_q1090_w5_seed7",
    "native_w20": "p60_patchtst_native_quantile_smoke_all_a_300_h5_h20_h30_ctx60_p15s15_dm16_l1_q1090_w20_seed7",
    "weighted_tail": "p60_patchtst_native_quantile_weightedtail_smoke_all_a_300_h5_h20_h30_ctx60_p15s15_dm16_l1_q1090_hw0522_lw2052_seed7",
    "init_tiny_w5": "p60_patchtst_native_quantile_init_tiny_seed7_smoke_all_a_300_h5_h20_h30_ctx60_p15s15_dm16_l1_q1090_w5_lr2e4_seed7",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="P60.3e validation-locked hybrid probabilistic selector.")
    parser.add_argument("--metrics-dir", type=Path, default=METRICS)
    parser.add_argument("--calibration-prefix", default="p60_probabilistic_quantile_calibration")
    parser.add_argument("--output-prefix", default="p60_hybrid_probabilistic_selector")
    return parser.parse_args()


def fmt(value: object, digits: int = 6) -> str:
    if value is None or pd.isna(value):
        return "nan"
    if isinstance(value, (float, np.floating)):
        return f"{float(value):.{digits}f}"
    return str(value)


def markdown_table(frame: pd.DataFrame, columns: list[str]) -> str:
    if frame.empty:
        return "(empty)"
    lines = ["|" + "|".join(columns) + "|", "|" + "|".join(["---"] * len(columns)) + "|"]
    for _, row in frame[columns].iterrows():
        lines.append("|" + "|".join(fmt(row[col]) for col in columns) + "|")
    return "\n".join(lines)


def load_calibration_candidates(metrics_dir: Path, prefix: str) -> pd.DataFrame:
    summary_path = metrics_dir / f"{prefix}_summary.csv"
    rows_path = metrics_dir / f"{prefix}_rows.csv"
    if not summary_path.exists() or not rows_path.exists():
        raise FileNotFoundError(f"missing calibration outputs for prefix={prefix}")
    summary = pd.read_csv(summary_path)
    rows = pd.read_csv(rows_path)
    if "split" not in summary.columns:
        raise ValueError("calibration summary must include split; rerun evaluate_p60_probabilistic_quantile_calibration.py")

    coverage = rows[rows["quantile"].astype(str) == "coverage_0.1_0.9"].copy()
    coverage = coverage.rename(columns={"coverage": "coverage_0.1_0.9"})
    coverage = coverage[["split", "model", "horizon", "coverage_0.1_0.9", "mean_interval_width"]]
    frame = summary.merge(coverage, on=["split", "model", "horizon"], how="left")
    frame = frame.rename(columns={"model": "candidate_label"})
    frame["source"] = "residual_calibration"
    frame["candidate_id"] = frame["source"] + "::" + frame["candidate_label"].astype(str)
    frame["mean_rankic"] = np.nan
    return frame[
        [
            "split",
            "source",
            "candidate_id",
            "candidate_label",
            "horizon",
            "mean_wql",
            "median_wql",
            "mean_pinball",
            "coverage_0.1_0.9",
            "mean_interval_width",
            "mean_rankic",
        ]
    ]


def load_native_candidates(metrics_dir: Path) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    for label, prefix in NATIVE_RUNS.items():
        path = metrics_dir / f"{prefix}_summary.csv"
        if not path.exists():
            raise FileNotFoundError(path)
        frame = pd.read_csv(path)
        frame = frame.rename(columns={"model": "raw_model", "coverage_0.1_0.9": "coverage_0.1_0.9"})
        frame["source"] = "native_quantile"
        frame["candidate_label"] = label
        frame["candidate_id"] = frame["source"] + "::" + frame["candidate_label"]
        frame["median_wql"] = np.nan
        frame["mean_pinball"] = np.nan
        frame = frame.rename(columns={"mean_interval_width_0.1_0.9": "mean_interval_width"})
        frames.append(
            frame[
                [
                    "split",
                    "source",
                    "candidate_id",
                    "candidate_label",
                    "horizon",
                    "mean_wql",
                    "median_wql",
                    "mean_pinball",
                    "coverage_0.1_0.9",
                    "mean_interval_width",
                    "mean_rankic",
                ]
            ]
        )
    return pd.concat(frames, ignore_index=True)


def build_selector(candidates: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    val = candidates[candidates["split"].astype(str) == "val"].copy()
    test = candidates[candidates["split"].astype(str) == "test"].copy()
    val = val.sort_values(["horizon", "mean_wql", "candidate_id"]).reset_index(drop=True)
    selection = val.groupby("horizon", as_index=False).head(1).copy()
    selection = selection.rename(
        columns={
            "mean_wql": "val_mean_wql",
            "coverage_0.1_0.9": "val_coverage_0.1_0.9",
            "mean_interval_width": "val_mean_interval_width",
            "mean_rankic": "val_mean_rankic",
        }
    )
    eval_rows = selection[
        [
            "horizon",
            "source",
            "candidate_id",
            "candidate_label",
            "val_mean_wql",
            "val_coverage_0.1_0.9",
            "val_mean_interval_width",
            "val_mean_rankic",
        ]
    ].merge(
        test[
            [
                "horizon",
                "candidate_id",
                "mean_wql",
                "coverage_0.1_0.9",
                "mean_interval_width",
                "mean_rankic",
            ]
        ].rename(
            columns={
                "mean_wql": "test_mean_wql",
                "coverage_0.1_0.9": "test_coverage_0.1_0.9",
                "mean_interval_width": "test_mean_interval_width",
                "mean_rankic": "test_mean_rankic",
            }
        ),
        on=["horizon", "candidate_id"],
        how="left",
    )

    oracle = test.sort_values(["horizon", "mean_wql", "candidate_id"]).groupby("horizon", as_index=False).head(1)
    oracle = oracle.rename(
        columns={
            "mean_wql": "oracle_test_mean_wql",
            "coverage_0.1_0.9": "oracle_test_coverage_0.1_0.9",
            "mean_rankic": "oracle_test_mean_rankic",
        }
    )
    oracle = oracle[
        [
            "horizon",
            "candidate_id",
            "candidate_label",
            "source",
            "oracle_test_mean_wql",
            "oracle_test_coverage_0.1_0.9",
            "oracle_test_mean_rankic",
        ]
    ]
    return candidates, eval_rows.sort_values("horizon"), oracle.sort_values("horizon")


def write_report(path: Path, candidates: pd.DataFrame, selection_eval: pd.DataFrame, oracle: pd.DataFrame) -> None:
    val_top = (
        candidates[candidates["split"].astype(str) == "val"]
        .sort_values(["horizon", "mean_wql", "candidate_id"])
        .groupby("horizon", as_index=False)
        .head(5)
    )
    eval_cols = [
        "horizon",
        "source",
        "candidate_label",
        "val_mean_wql",
        "test_mean_wql",
        "test_coverage_0.1_0.9",
        "test_mean_rankic",
    ]
    val_cols = ["horizon", "source", "candidate_label", "mean_wql", "coverage_0.1_0.9", "mean_rankic"]
    oracle_cols = [
        "horizon",
        "source",
        "candidate_label",
        "oracle_test_mean_wql",
        "oracle_test_coverage_0.1_0.9",
        "oracle_test_mean_rankic",
    ]
    macro_wql = float(selection_eval["test_mean_wql"].mean())
    lines = [
        "# P60.3e Hybrid Probabilistic Selector",
        "",
        "This selector uses only validation WQL to choose one probabilistic candidate per horizon.",
        "It then reports test WQL/coverage for the locked choices. The oracle table is diagnostic only and must not be used as the deployed rule.",
        "",
        f"- locked test macro WQL: {macro_wql:.6f}",
        "",
        "## Locked Selection",
        "",
        markdown_table(selection_eval, eval_cols),
        "",
        "## Validation Top 5 Per Horizon",
        "",
        markdown_table(val_top, val_cols),
        "",
        "## Test Oracle Diagnostic",
        "",
        markdown_table(oracle, oracle_cols),
        "",
        "## Interpretation",
        "",
        "- The selector is scientifically safer than picking the best test row, but validation residual quantile calibration can be optimistic.",
        "- If a native quantile head wins only on test but not validation, it should be reported as a research clue rather than the locked probabilistic policy.",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    calibration = load_calibration_candidates(args.metrics_dir, args.calibration_prefix)
    native = load_native_candidates(args.metrics_dir)
    candidates = pd.concat([calibration, native], ignore_index=True)
    candidates, selection_eval, oracle = build_selector(candidates)

    candidates_path = args.metrics_dir / f"{args.output_prefix}_candidates.csv"
    selection_path = args.metrics_dir / f"{args.output_prefix}_selection_eval.csv"
    oracle_path = args.metrics_dir / f"{args.output_prefix}_test_oracle.csv"
    report_path = args.metrics_dir / f"{args.output_prefix}_report.md"
    candidates.to_csv(candidates_path, index=False, float_format="%.12g")
    selection_eval.to_csv(selection_path, index=False, float_format="%.12g")
    oracle.to_csv(oracle_path, index=False, float_format="%.12g")
    write_report(report_path, candidates, selection_eval, oracle)
    print(f"wrote {candidates_path}")
    print(f"wrote {selection_path}")
    print(f"wrote {oracle_path}")
    print(f"wrote {report_path}")
    print(selection_eval.to_string(index=False))


if __name__ == "__main__":
    main()
