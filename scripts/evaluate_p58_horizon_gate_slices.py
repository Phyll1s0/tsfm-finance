from __future__ import annotations

import argparse
import os
import re
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(PROJECT_ROOT / ".cache" / "matplotlib"))

SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

import numpy as np
import pandas as pd
import torch

from evaluate_p57_multires_context_gate import (
    add_candidate_predictions,
    load_model,
    merge_scores,
    rankic_by_date,
    safe_float,
    score_model,
    threshold_by_horizon,
)
from train_p53_learned_token_lm import resolve_device


GATE_RE = re.compile(r"^gate_(low_disagreement|high_disagreement)_q([0-9.]+)_a([0-9.]+)$")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="P58.2 rolling/date-slice audit for horizon-specific multi-resolution context gate."
    )
    parser.add_argument("--cache-dir", default=str(PROJECT_ROOT / "data" / "processed" / "p53_token_cache"))
    parser.add_argument("--short-val-cache-prefix", default="p57_p53_all_a_300_shortctx60_token_cache_fullval")
    parser.add_argument("--short-test-cache-prefix", default="p56b_p53_all_a_300_horizon_aware_token_cache_fulltest")
    parser.add_argument("--long-val-cache-prefix", default="p57_p53_all_a_300_longctx120_token_cache_full_valtest")
    parser.add_argument("--long-test-cache-prefix", default="p57_p53_all_a_300_longctx120_token_cache_full_valtest")
    parser.add_argument("--short-model", default=str(PROJECT_ROOT / "results" / "models" / "p53_all_a_300_cached_horizon_adapter_cuda.pt"))
    parser.add_argument("--long-model", default=str(PROJECT_ROOT / "results" / "models" / "p57_p53_all_a_300_longtoken_ctx120_cached_adapter_pilot.pt"))
    parser.add_argument("--short-context", type=int, default=60)
    parser.add_argument("--long-context", type=int, default=120)
    parser.add_argument("--selection-csv", default=str(PROJECT_ROOT / "results" / "metrics" / "p58_horizon_specific_context_gate_selection.csv"))
    parser.add_argument("--global-candidate", default="gate_high_disagreement_q0.20_a0.50")
    parser.add_argument("--horizon-score-weights", type=float, nargs="+", default=[0.25, 0.50, 2.00, 2.50])
    parser.add_argument("--batch-size", type=int, default=2048)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--output-prefix", default="p58_horizon_gate_slices")
    return parser.parse_args()


def parse_candidate(label: str) -> dict[str, object]:
    if label in {"short_only", "long_only"}:
        return {"kind": label}
    if label.startswith("blend_w"):
        return {"kind": "blend", "weight": float(label.removeprefix("blend_w"))}
    match = GATE_RE.match(label)
    if match:
        return {
            "kind": "gate",
            "direction": match.group(1),
            "quantile": float(match.group(2)),
            "alpha": float(match.group(3)),
        }
    raise ValueError(f"cannot parse candidate label: {label}")


def score_split(
    args: argparse.Namespace,
    split: str,
    short_model: torch.nn.Module,
    short_checkpoint: dict[str, object],
    long_model: torch.nn.Module,
    long_checkpoint: dict[str, object],
    device: torch.device,
) -> pd.DataFrame:
    cache_dir = Path(args.cache_dir)
    short_prefix = args.short_val_cache_prefix if split == "val" else args.short_test_cache_prefix
    long_prefix = args.long_val_cache_prefix if split == "val" else args.long_test_cache_prefix
    short = score_model(
        short_model,
        short_checkpoint,
        cache_dir,
        short_prefix,
        int(args.short_context),
        split,
        device,
        args,
        "short",
    )
    long = score_model(
        long_model,
        long_checkpoint,
        cache_dir,
        long_prefix,
        int(args.long_context),
        split,
        device,
        args,
        "long",
    )
    return merge_scores(short, long)


def candidate_predictions(
    frame: pd.DataFrame,
    val: pd.DataFrame,
    labels: list[str],
) -> dict[str, np.ndarray]:
    out: dict[str, np.ndarray] = {}
    for label in sorted(set(labels)):
        candidate = parse_candidate(label)
        thresholds = None
        if candidate["kind"] == "gate":
            thresholds = threshold_by_horizon(val, float(candidate["quantile"]))
        out[label] = add_candidate_predictions(frame, candidate, thresholds)
    return out


def add_test_slice(rankic: pd.DataFrame) -> pd.DataFrame:
    out = rankic.copy()
    dates = pd.to_datetime(out["origin_date"], errors="coerce")
    out["test_slice"] = [
        f"{date.year}H{1 if date.month <= 6 else 2}" if pd.notna(date) else "unknown"
        for date in dates
    ]
    return out


def summarize_rankic(rankic: pd.DataFrame, weights_by_horizon: dict[int, float]) -> tuple[pd.DataFrame, pd.DataFrame]:
    overall_rows: list[dict[str, object]] = []
    slice_rows: list[dict[str, object]] = []
    for model, model_frame in rankic.groupby("model", sort=False):
        values: dict[int, float] = {}
        for horizon, horizon_frame in model_frame.groupby("horizon", sort=True):
            values[int(horizon)] = float(horizon_frame["rankic"].mean())
            row = {
                "model": model,
                "test_slice": "all_test",
                "horizon": int(horizon),
                "mean_rankic": float(horizon_frame["rankic"].mean()),
                "positive_rate": float((horizon_frame["rankic"] > 0).mean()),
                "date_count": int(len(horizon_frame)),
                "mean_asset_count": float(horizon_frame["asset_count"].mean()),
            }
            slice_rows.append(row)
        pairs = [(value, weights_by_horizon.get(horizon, 1.0)) for horizon, value in values.items()]
        weighted = sum(value * weight for value, weight in pairs) / max(sum(weight for _, weight in pairs), 1e-8)
        overall_rows.append(
            {
                "model": model,
                "rankic_weighted": float(weighted),
                "rankic_macro": float(np.nanmean(list(values.values()))),
                **{f"h{horizon}_rankic_mean": value for horizon, value in values.items()},
            }
        )

    sliced = add_test_slice(rankic)
    for (model, test_slice, horizon), group in sliced.groupby(["model", "test_slice", "horizon"], sort=True):
        slice_rows.append(
            {
                "model": model,
                "test_slice": test_slice,
                "horizon": int(horizon),
                "mean_rankic": float(group["rankic"].mean()),
                "positive_rate": float((group["rankic"] > 0).mean()),
                "date_count": int(len(group)),
                "mean_asset_count": float(group["asset_count"].mean()),
            }
        )
    return pd.DataFrame(overall_rows).sort_values("rankic_weighted", ascending=False), pd.DataFrame(slice_rows)


def prediction_frame(frame: pd.DataFrame, pred: np.ndarray, model: str) -> pd.DataFrame:
    out = frame[["split", "symbol", "origin_date", "horizon", "true_return"]].copy()
    out["pred_return"] = pred
    rankic = rankic_by_date(out, "pred_return")
    rankic["model"] = model
    return rankic


def write_report(path: Path, overall: pd.DataFrame, slices: pd.DataFrame, selection: pd.DataFrame) -> None:
    lines = [
        "# P58.2 Horizon Gate Rolling Slice Audit",
        "",
        "This audit recomputes common-full short/long context scores and evaluates the P58.1 horizon-specific validation rule by date slices.",
        "",
        "## P58.1 Selection",
        "",
        "| horizon | selected model |",
        "|---:|---|",
    ]
    for row in selection.sort_values("horizon").to_dict("records"):
        lines.append(f"| {int(row['horizon'])} | {row['selected_model']} |")
    lines.extend(
        [
            "",
            "## Overall Test",
            "",
            "| model | weighted | macro | h1 | h5 | h20 | h30 |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for row in overall.to_dict("records"):
        lines.append(
            "| {model} | {weighted:.6f} | {macro:.6f} | {h1:.6f} | {h5:.6f} | {h20:.6f} | {h30:.6f} |".format(
                model=row["model"],
                weighted=safe_float(row["rankic_weighted"]),
                macro=safe_float(row["rankic_macro"]),
                h1=safe_float(row.get("h1_rankic_mean", np.nan)),
                h5=safe_float(row.get("h5_rankic_mean", np.nan)),
                h20=safe_float(row.get("h20_rankic_mean", np.nan)),
                h30=safe_float(row.get("h30_rankic_mean", np.nan)),
            )
        )
    lines.extend(
        [
            "",
            "## Slice Summary",
            "",
            "| slice | horizon | model | mean RankIC | positive rate | dates | mean assets |",
            "|---|---:|---|---:|---:|---:|---:|",
        ]
    )
    keep = slices[slices["test_slice"] != "all_test"].copy()
    for row in keep.sort_values(["test_slice", "horizon", "model"]).to_dict("records"):
        lines.append(
            "| {slice} | {horizon} | {model} | {rankic:.6f} | {pos:.2%} | {dates} | {assets:.2f} |".format(
                slice=row["test_slice"],
                horizon=int(row["horizon"]),
                model=row["model"],
                rankic=safe_float(row["mean_rankic"]),
                pos=safe_float(row["positive_rate"]),
                dates=int(row["date_count"]),
                assets=safe_float(row["mean_asset_count"]),
            )
        )
    lines.extend(
        [
            "",
            "Interpretation:",
            "- A robust gate should beat short_only in more than one date slice, not just in the all-test average.",
            "- If a horizon fails in recent slices, keep the simpler P57.8 global gate or short_only for that horizon.",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    device = resolve_device(args.device)
    short_model, short_checkpoint = load_model(Path(args.short_model), int(args.short_context), device)
    long_model, long_checkpoint = load_model(Path(args.long_model), int(args.long_context), device)
    val = score_split(args, "val", short_model, short_checkpoint, long_model, long_checkpoint, device)
    test = score_split(args, "test", short_model, short_checkpoint, long_model, long_checkpoint, device)
    selection = pd.read_csv(args.selection_csv)
    selected_by_horizon = {int(row["horizon"]): str(row["selected_model"]) for row in selection.to_dict("records")}
    labels = ["short_only", "long_only", args.global_candidate] + list(selected_by_horizon.values())
    preds = candidate_predictions(test, val, labels)

    horizon_pred = np.full(len(test), np.nan, dtype=np.float32)
    horizons = sorted(int(value) for value in test["horizon"].unique())
    for horizon in horizons:
        label = selected_by_horizon[horizon]
        mask = test["horizon"].astype(int).to_numpy() == horizon
        horizon_pred[mask] = preds[label][mask]

    rankic_frames = [
        prediction_frame(test, preds["short_only"], "short_only"),
        prediction_frame(test, preds["long_only"], "long_only"),
        prediction_frame(test, preds[args.global_candidate], f"global_val_selected:{args.global_candidate}"),
        prediction_frame(test, horizon_pred, "horizon_specific_val_selected"),
    ]
    rankic = pd.concat(rankic_frames, ignore_index=True)
    weights_by_horizon = {
        horizon: float(args.horizon_score_weights[idx])
        for idx, horizon in enumerate(horizons)
        if idx < len(args.horizon_score_weights)
    }
    overall, slices = summarize_rankic(rankic, weights_by_horizon)

    metrics_dir = PROJECT_ROOT / "results" / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    prefix = args.output_prefix
    rankic_path = metrics_dir / f"{prefix}_rankic_by_date.csv"
    overall_path = metrics_dir / f"{prefix}_overall_summary.csv"
    slice_path = metrics_dir / f"{prefix}_slice_summary.csv"
    report_path = metrics_dir / f"{prefix}_report.md"
    rankic.to_csv(rankic_path, index=False)
    overall.to_csv(overall_path, index=False)
    slices.to_csv(slice_path, index=False)
    write_report(report_path, overall, slices, selection)
    print(f"wrote {rankic_path}")
    print(f"wrote {overall_path}")
    print(f"wrote {slice_path}")
    print(f"wrote {report_path}")
    print(overall.to_string(index=False))


if __name__ == "__main__":
    main()
