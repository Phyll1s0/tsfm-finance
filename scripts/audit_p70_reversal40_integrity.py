#!/usr/bin/env python3
"""Audit the h12 reversal baselines before P70 residual fine-tuning.

The goal is to verify that strong simple factors such as reversal_40 are
causal with respect to the origin date and to flag split-boundary label overlap.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="P70 reversal_40 integrity audit.")
    parser.add_argument(
        "--features",
        default=str(PROJECT_ROOT / "data" / "processed" / "p63_all_a_300_features_h12.csv"),
    )
    parser.add_argument(
        "--same-window-directions",
        default=str(
            PROJECT_ROOT
            / "results"
            / "metrics"
            / "p64_all_a_300_h12_n24_same_window_leaderboard_directions.csv"
        ),
    )
    parser.add_argument("--horizon", type=int, default=12)
    parser.add_argument("--reversal-lookback", type=int, default=40)
    parser.add_argument("--output-prefix", default="p70_reversal40_integrity_audit")
    return parser.parse_args()


def fmt(value: float, digits: int = 6) -> str:
    if pd.isna(value):
        return "n/a"
    return f"{float(value):.{digits}f}"


def safe_corr(left: pd.Series, right: pd.Series) -> float:
    clean = pd.concat([left, right], axis=1).dropna()
    if len(clean) < 3 or clean.iloc[:, 0].nunique() < 2 or clean.iloc[:, 1].nunique() < 2:
        return float("nan")
    return float(clean.iloc[:, 0].corr(clean.iloc[:, 1]))


def load_features(path: Path) -> pd.DataFrame:
    cols = ["symbol", "date", "log_close", "target_return_12", "split"]
    frame = pd.read_csv(path, usecols=cols)
    frame["date"] = pd.to_datetime(frame["date"])
    frame["log_close"] = pd.to_numeric(frame["log_close"], errors="coerce")
    frame["target_return_12"] = pd.to_numeric(frame["target_return_12"], errors="coerce")
    frame = frame.dropna(subset=["symbol", "date", "log_close"]).copy()
    frame = frame.sort_values(["symbol", "date"]).reset_index(drop=True)
    return frame


def add_positional_checks(frame: pd.DataFrame, horizon: int, lookback: int) -> pd.DataFrame:
    out = frame.copy()
    group = out.groupby("symbol", sort=False)
    out["future_date_h"] = group["date"].shift(-horizon)
    out["future_log_close_h"] = group["log_close"].shift(-horizon)
    out["prev_date_lb"] = group["date"].shift(lookback)
    out["prev_log_close_lb"] = group["log_close"].shift(lookback)
    out["recomputed_target_h"] = out["future_log_close_h"] - out["log_close"]
    out["past_return_lb"] = out["log_close"] - out["prev_log_close_lb"]
    out["recomputed_reversal_lb"] = -out["past_return_lb"]
    out["target_abs_error"] = (out["target_return_12"] - out["recomputed_target_h"]).abs()
    out["future_split_h"] = group["split"].shift(-horizon)
    out["prev_split_lb"] = group["split"].shift(lookback)
    out["label_crosses_split"] = out["split"].ne(out["future_split_h"]) & out["future_split_h"].notna()
    out["reversal_uses_future_split"] = out["split"].ne(out["prev_split_lb"]) & out["prev_split_lb"].notna()
    return out


def summarize_target_consistency(frame: pd.DataFrame) -> pd.DataFrame:
    checks = frame.dropna(subset=["target_return_12", "recomputed_target_h"]).copy()
    rows = []
    for split, group in checks.groupby("split", sort=True):
        rows.append(
            {
                "split": split,
                "row_count": int(len(group)),
                "mean_abs_target_error": float(group["target_abs_error"].mean()),
                "max_abs_target_error": float(group["target_abs_error"].max()),
                "mismatch_gt_1e_10": int((group["target_abs_error"] > 1e-10).sum()),
                "mismatch_gt_1e_8": int((group["target_abs_error"] > 1e-8).sum()),
                "label_cross_split_rows": int(group["label_crosses_split"].sum()),
                "label_cross_split_rate": float(group["label_crosses_split"].mean()),
            }
        )
    rows.append(
        {
            "split": "ALL",
            "row_count": int(len(checks)),
            "mean_abs_target_error": float(checks["target_abs_error"].mean()),
            "max_abs_target_error": float(checks["target_abs_error"].max()),
            "mismatch_gt_1e_10": int((checks["target_abs_error"] > 1e-10).sum()),
            "mismatch_gt_1e_8": int((checks["target_abs_error"] > 1e-8).sum()),
            "label_cross_split_rows": int(checks["label_crosses_split"].sum()),
            "label_cross_split_rate": float(checks["label_crosses_split"].mean()),
        }
    )
    return pd.DataFrame(rows)


def summarize_reversal_causality(frame: pd.DataFrame) -> pd.DataFrame:
    checks = frame.dropna(subset=["recomputed_reversal_lb"]).copy()
    rows = []
    for split, group in checks.groupby("split", sort=True):
        rows.append(
            {
                "split": split,
                "row_count": int(len(group)),
                "reversal_prev_split_cross_rows": int(group["reversal_uses_future_split"].sum()),
                "reversal_prev_split_cross_rate": float(group["reversal_uses_future_split"].mean()),
                "target_corr_with_past_return": safe_corr(group["target_return_12"], group["past_return_lb"]),
                "target_corr_with_reversal": safe_corr(group["target_return_12"], group["recomputed_reversal_lb"]),
            }
        )
    rows.append(
        {
            "split": "ALL",
            "row_count": int(len(checks)),
            "reversal_prev_split_cross_rows": int(checks["reversal_uses_future_split"].sum()),
            "reversal_prev_split_cross_rate": float(checks["reversal_uses_future_split"].mean()),
            "target_corr_with_past_return": safe_corr(checks["target_return_12"], checks["past_return_lb"]),
            "target_corr_with_reversal": safe_corr(checks["target_return_12"], checks["recomputed_reversal_lb"]),
        }
    )
    return pd.DataFrame(rows)


def audit_direction_reproduction(path: Path, frame: pd.DataFrame, lookback: int) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame(
            [
                {
                    "model": "reversal_40",
                    "row_count": 0,
                    "mean_abs_score_error": np.nan,
                    "max_abs_score_error": np.nan,
                    "mismatch_gt_1e_10": np.nan,
                    "note": f"directions file not found: {path}",
                }
            ]
        )
    directions = pd.read_csv(path)
    directions = directions[directions["model"] == f"reversal_{lookback}"].copy()
    if directions.empty:
        return pd.DataFrame(
            [
                {
                    "model": f"reversal_{lookback}",
                    "row_count": 0,
                    "mean_abs_score_error": np.nan,
                    "max_abs_score_error": np.nan,
                    "mismatch_gt_1e_10": np.nan,
                    "note": "model absent from directions",
                }
            ]
        )
    directions["context_end"] = pd.to_datetime(directions["context_end"])
    directions["pred_return"] = pd.to_numeric(directions["pred_return"], errors="coerce")
    key = frame[["symbol", "date", "recomputed_reversal_lb"]].rename(columns={"date": "context_end"})
    merged = directions.merge(key, on=["symbol", "context_end"], how="left")
    merged["score_abs_error"] = (merged["pred_return"] - merged["recomputed_reversal_lb"]).abs()
    clean = merged.dropna(subset=["score_abs_error"])
    return pd.DataFrame(
        [
            {
                "model": f"reversal_{lookback}",
                "row_count": int(len(clean)),
                "mean_abs_score_error": float(clean["score_abs_error"].mean()) if len(clean) else np.nan,
                "max_abs_score_error": float(clean["score_abs_error"].max()) if len(clean) else np.nan,
                "mismatch_gt_1e_10": int((clean["score_abs_error"] > 1e-10).sum()) if len(clean) else np.nan,
                "note": "same-window direction scores match recomputed reversal if errors are near zero",
            }
        ]
    )


def split_boundary_table(frame: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for split, group in frame.groupby("split", sort=True):
        rows.append(
            {
                "split": split,
                "origin_min": group["date"].min().strftime("%Y-%m-%d"),
                "origin_max": group["date"].max().strftime("%Y-%m-%d"),
                "future_h_min": group["future_date_h"].min().strftime("%Y-%m-%d")
                if group["future_date_h"].notna().any()
                else "",
                "future_h_max": group["future_date_h"].max().strftime("%Y-%m-%d")
                if group["future_date_h"].notna().any()
                else "",
                "rows": int(len(group)),
                "label_cross_split_rows": int(group["label_crosses_split"].sum()),
            }
        )
    return pd.DataFrame(rows)


def md_table(frame: pd.DataFrame) -> str:
    if frame.empty:
        return "(empty)\n"
    lines = [
        "| " + " | ".join(frame.columns) + " |",
        "| " + " | ".join("---" for _ in frame.columns) + " |",
    ]
    for row in frame.to_dict("records"):
        values = []
        for col in frame.columns:
            value = row[col]
            if isinstance(value, float):
                values.append(fmt(value))
            else:
                values.append(str(value))
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines) + "\n"


def write_report(
    path: Path,
    target_summary: pd.DataFrame,
    reversal_summary: pd.DataFrame,
    direction_summary: pd.DataFrame,
    boundaries: pd.DataFrame,
    horizon: int,
    lookback: int,
) -> None:
    target_ok = bool((target_summary.loc[target_summary["split"] == "ALL", "max_abs_target_error"].iloc[0]) < 1e-8)
    score_ok = bool(
        direction_summary["max_abs_score_error"].notna().any()
        and direction_summary["max_abs_score_error"].dropna().max() < 1e-8
    )
    cross_rows = int(target_summary.loc[target_summary["split"] == "ALL", "label_cross_split_rows"].iloc[0])
    lines = [
        "# P70 Reversal40 Integrity Audit",
        "",
        f"- horizon: {horizon}",
        f"- reversal lookback: {lookback}",
        "",
        "## Verdict",
        "",
        f"- Target recomputation matches feature labels: `{target_ok}`.",
        f"- Same-window reversal score reproduction matches recomputation: `{score_ok}`.",
        f"- Label rows whose future horizon crosses split boundary: `{cross_rows}`.",
        "",
        "Interpretation: reversal_40 itself is causal because it uses `log_close[t] - log_close[t-40]`. "
        "Split-crossing label rows are a training-protocol risk for learned models near boundaries, "
        "not a future-information leak inside the reversal score.",
        "",
        "## Target Consistency",
        "",
        md_table(target_summary),
        "",
        "## Reversal Causality",
        "",
        md_table(reversal_summary),
        "",
        "## Same-window Direction Score Reproduction",
        "",
        md_table(direction_summary),
        "",
        "## Split Boundary Audit",
        "",
        md_table(boundaries),
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    out_dir = PROJECT_ROOT / "results" / "metrics"
    out_dir.mkdir(parents=True, exist_ok=True)
    prefix = args.output_prefix

    features = load_features(Path(args.features))
    checked = add_positional_checks(features, args.horizon, args.reversal_lookback)
    target_summary = summarize_target_consistency(checked)
    reversal_summary = summarize_reversal_causality(checked)
    direction_summary = audit_direction_reproduction(Path(args.same_window_directions), checked, args.reversal_lookback)
    boundaries = split_boundary_table(checked)

    target_summary.to_csv(out_dir / f"{prefix}_target_consistency.csv", index=False)
    reversal_summary.to_csv(out_dir / f"{prefix}_reversal_causality.csv", index=False)
    direction_summary.to_csv(out_dir / f"{prefix}_direction_reproduction.csv", index=False)
    boundaries.to_csv(out_dir / f"{prefix}_split_boundaries.csv", index=False)
    write_report(
        out_dir / f"{prefix}_report.md",
        target_summary,
        reversal_summary,
        direction_summary,
        boundaries,
        args.horizon,
        args.reversal_lookback,
    )
    print(f"Wrote {out_dir / f'{prefix}_report.md'}")


if __name__ == "__main__":
    main()
