from __future__ import annotations

import argparse
import os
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
from evaluate_p58_horizon_gate_slices import parse_candidate
from train_p53_learned_token_lm import resolve_device


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="P58.3 validation-selected guarded context gate for multi-resolution P53 predictions."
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
    parser.add_argument("--guard-quantiles", type=float, nargs="+", default=[0.2, 0.4, 0.6, 0.8])
    parser.add_argument("--horizon-score-weights", type=float, nargs="+", default=[0.25, 0.50, 2.00, 2.50])
    parser.add_argument("--batch-size", type=int, default=2048)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--output-prefix", default="p58_guarded_context_gate")
    return parser.parse_args()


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


def add_base_predictions(frame: pd.DataFrame, val: pd.DataFrame, selection: pd.DataFrame, global_label: str) -> pd.DataFrame:
    out = frame.copy()
    selected_by_horizon = {int(row["horizon"]): str(row["selected_model"]) for row in selection.to_dict("records")}
    labels = ["short_only", "long_only", global_label] + list(selected_by_horizon.values())
    preds: dict[str, np.ndarray] = {}
    for label in sorted(set(labels)):
        candidate = parse_candidate(label)
        thresholds = threshold_by_horizon(val, float(candidate["quantile"])) if candidate["kind"] == "gate" else None
        preds[label] = add_candidate_predictions(out, candidate, thresholds)
    out["pred_short_only"] = preds["short_only"]
    out["pred_long_only"] = preds["long_only"]
    out["pred_global_gate"] = preds[global_label]
    horizon_pred = np.full(len(out), np.nan, dtype=np.float32)
    for horizon, label in selected_by_horizon.items():
        mask = out["horizon"].astype(int).to_numpy() == int(horizon)
        horizon_pred[mask] = preds[label][mask]
    out["pred_horizon_gate"] = horizon_pred
    return out


def group_regime_features(frame: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for (origin_date, horizon), group in frame.groupby(["origin_date", "horizon"], sort=False):
        short_rank = group["pred_short"].rank(method="average", pct=True)
        long_rank = group["pred_long"].rank(method="average", pct=True)
        delta_rank = long_rank - short_rank
        corr = short_rank.corr(long_rank)
        rows.append(
            {
                "origin_date": origin_date,
                "horizon": int(horizon),
                "mean_abs_delta": float(group["abs_delta_long_short"].mean()),
                "p80_abs_delta": float(group["abs_delta_long_short"].quantile(0.8)),
                "std_delta": float(group["delta_long_short"].std(ddof=0)),
                "rank_disagreement": float(delta_rank.abs().mean()),
                "rank_disagreement_p80": float(delta_rank.abs().quantile(0.8)),
                "short_dispersion": float(group["pred_short"].std(ddof=0)),
                "long_dispersion": float(group["pred_long"].std(ddof=0)),
                "short_long_rank_corr": float(corr) if pd.notna(corr) else 0.0,
                "asset_count": int(len(group)),
            }
        )
    return pd.DataFrame(rows)


def apply_group_guard(
    frame: pd.DataFrame,
    group_features: pd.DataFrame,
    feature: str,
    direction: str,
    thresholds: dict[int, float],
    gated_pred_col: str,
) -> tuple[np.ndarray, np.ndarray]:
    feature_map = group_features.set_index(["origin_date", "horizon"])[feature].to_dict()
    values = np.asarray(
        [feature_map[(row.origin_date, int(row.horizon))] for row in frame[["origin_date", "horizon"]].itertuples(index=False)],
        dtype=float,
    )
    horizon_values = frame["horizon"].astype(int).to_numpy()
    threshold_values = np.asarray([thresholds[int(horizon)] for horizon in horizon_values], dtype=float)
    if direction == "high":
        use_gate = values >= threshold_values
    elif direction == "low":
        use_gate = values <= threshold_values
    else:
        raise ValueError(f"unknown direction: {direction}")
    pred = np.where(use_gate, frame[gated_pred_col].to_numpy(dtype=float), frame["pred_short_only"].to_numpy(dtype=float))
    return pred, use_gate


def metric_row(frame: pd.DataFrame, pred: np.ndarray, model: str, weights_by_horizon: dict[int, float]) -> tuple[dict[str, object], pd.DataFrame]:
    eval_frame = frame[["split", "symbol", "origin_date", "horizon", "true_return"]].copy()
    eval_frame["pred_return"] = pred
    rankic = rankic_by_date(eval_frame, "pred_return")
    rankic["model"] = model
    values: dict[int, float] = {}
    row: dict[str, object] = {"model": model}
    for horizon, group in rankic.groupby("horizon", sort=True):
        value = float(group["rankic"].mean())
        values[int(horizon)] = value
        row[f"h{int(horizon)}_rankic_mean"] = value
        row[f"h{int(horizon)}_positive_rate"] = float((group["rankic"] > 0).mean())
    pairs = [(value, weights_by_horizon.get(horizon, 1.0)) for horizon, value in values.items()]
    row["rankic_weighted"] = float(sum(value * weight for value, weight in pairs) / max(sum(weight for _, weight in pairs), 1e-8))
    row["rankic_macro"] = float(np.nanmean(list(values.values()))) if values else float("nan")
    row["date_count"] = int(rankic["origin_date"].nunique()) if not rankic.empty else 0
    row["mean_asset_count"] = float(rankic["asset_count"].mean()) if not rankic.empty else float("nan")
    return row, rankic


def summarize_slices(rankic: pd.DataFrame, weights_by_horizon: dict[int, float]) -> pd.DataFrame:
    data = rankic.copy()
    dates = pd.to_datetime(data["origin_date"], errors="coerce")
    data["test_slice"] = [
        f"{date.year}H{1 if date.month <= 6 else 2}" if pd.notna(date) else "unknown"
        for date in dates
    ]
    rows: list[dict[str, object]] = []
    for (model, test_slice), group in data.groupby(["model", "test_slice"], sort=True):
        values: dict[int, float] = {}
        for horizon, horizon_group in group.groupby("horizon", sort=True):
            values[int(horizon)] = float(horizon_group["rankic"].mean())
        pairs = [(value, weights_by_horizon.get(horizon, 1.0)) for horizon, value in values.items()]
        rows.append(
            {
                "model": model,
                "test_slice": test_slice,
                "rankic_weighted": float(sum(value * weight for value, weight in pairs) / max(sum(weight for _, weight in pairs), 1e-8)),
                "rankic_macro": float(np.nanmean(list(values.values()))) if values else float("nan"),
                **{f"h{horizon}_rankic_mean": value for horizon, value in values.items()},
            }
        )
    return pd.DataFrame(rows).sort_values(["test_slice", "rankic_weighted"], ascending=[True, False])


def evaluate_guard_candidates(
    val: pd.DataFrame,
    test: pd.DataFrame,
    args: argparse.Namespace,
    weights_by_horizon: dict[int, float],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    val_groups = group_regime_features(val)
    test_groups = group_regime_features(test)
    features = [
        "mean_abs_delta",
        "p80_abs_delta",
        "std_delta",
        "rank_disagreement",
        "rank_disagreement_p80",
        "short_dispersion",
        "long_dispersion",
        "short_long_rank_corr",
    ]
    val_rows: list[dict[str, object]] = []
    test_rows: list[dict[str, object]] = []
    rankic_frames: list[pd.DataFrame] = []
    guard_specs: list[dict[str, object]] = []

    baselines = {
        "short_only": val["pred_short_only"].to_numpy(dtype=float),
        "long_only": val["pred_long_only"].to_numpy(dtype=float),
        "global_gate": val["pred_global_gate"].to_numpy(dtype=float),
        "horizon_gate": val["pred_horizon_gate"].to_numpy(dtype=float),
    }
    test_baselines = {
        "short_only": test["pred_short_only"].to_numpy(dtype=float),
        "long_only": test["pred_long_only"].to_numpy(dtype=float),
        "global_gate": test["pred_global_gate"].to_numpy(dtype=float),
        "horizon_gate": test["pred_horizon_gate"].to_numpy(dtype=float),
    }
    for model, pred in baselines.items():
        row, _ = metric_row(val, pred, model, weights_by_horizon)
        row["candidate_type"] = "baseline"
        row["guard_active_rate"] = 1.0 if model != "short_only" else 0.0
        val_rows.append(row)
    for model, pred in test_baselines.items():
        row, rankic = metric_row(test, pred, model, weights_by_horizon)
        row["candidate_type"] = "baseline"
        row["guard_active_rate"] = 1.0 if model != "short_only" else 0.0
        test_rows.append(row)
        rankic_frames.append(rankic)

    for gated_col, gated_name in [("pred_horizon_gate", "horizon_gate"), ("pred_global_gate", "global_gate")]:
        for feature in features:
            for direction in ["high", "low"]:
                for quantile in args.guard_quantiles:
                    thresholds: dict[int, float] = {}
                    for horizon, group in val_groups.groupby("horizon", sort=True):
                        thresholds[int(horizon)] = safe_float(group[feature].quantile(float(quantile)))
                    label = f"guard_{gated_name}_{feature}_{direction}_q{float(quantile):.2f}"
                    val_pred, val_active = apply_group_guard(val, val_groups, feature, direction, thresholds, gated_col)
                    row, _ = metric_row(val, val_pred, label, weights_by_horizon)
                    row["candidate_type"] = "guard"
                    row["guard_source"] = gated_name
                    row["guard_feature"] = feature
                    row["guard_direction"] = direction
                    row["guard_quantile"] = float(quantile)
                    row["guard_active_rate"] = float(val_active.mean())
                    val_rows.append(row)
                    guard_specs.append(
                        {
                            "model": label,
                            "gated_col": gated_col,
                            "guard_source": gated_name,
                            "guard_feature": feature,
                            "guard_direction": direction,
                            "guard_quantile": float(quantile),
                            "thresholds": thresholds,
                        }
                    )

    val_summary = pd.DataFrame(val_rows).sort_values(["rankic_weighted", "rankic_macro"], ascending=False)
    selected_label = str(val_summary.iloc[0]["model"])
    selected_spec = next((spec for spec in guard_specs if spec["model"] == selected_label), None)
    if selected_spec is not None:
        test_pred, test_active = apply_group_guard(
            test,
            test_groups,
            str(selected_spec["guard_feature"]),
            str(selected_spec["guard_direction"]),
            selected_spec["thresholds"],
            str(selected_spec["gated_col"]),
        )
        test_row, test_rankic = metric_row(test, test_pred, selected_label, weights_by_horizon)
        test_row["candidate_type"] = "guard"
        test_row["guard_source"] = selected_spec["guard_source"]
        test_row["guard_feature"] = selected_spec["guard_feature"]
        test_row["guard_direction"] = selected_spec["guard_direction"]
        test_row["guard_quantile"] = selected_spec["guard_quantile"]
        test_row["guard_active_rate"] = float(test_active.mean())
        test_rows.append(test_row)
        rankic_frames.append(test_rankic)
    test_summary = pd.DataFrame(test_rows)
    selected_test = test_summary[test_summary["model"] == selected_label].copy()
    keep_models = {"short_only", "long_only", "global_gate", "horizon_gate", selected_label}
    rankic = pd.concat(
        [frame for frame in rankic_frames if not frame.empty and str(frame["model"].iloc[0]) in keep_models],
        ignore_index=True,
    )
    return val_summary, test_summary, selected_test, rankic


def write_report(
    path: Path,
    val_summary: pd.DataFrame,
    test_summary: pd.DataFrame,
    selected_test: pd.DataFrame,
    slices: pd.DataFrame,
) -> None:
    selected = selected_test.iloc[0].to_dict() if not selected_test.empty else {}
    lines = [
        "# P58.3 Guarded Context Gate",
        "",
        "This experiment keeps P57/P58 short/long Transformer scores fixed and chooses a validation-only guard. The guard either uses the gated multi-resolution prediction or falls back to short-only for each date/horizon regime.",
        "",
        "## Validation Top 10",
        "",
        "| rank | model | weighted | macro | active | h1 | h5 | h20 | h30 |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for idx, row in enumerate(val_summary.head(10).to_dict("records"), start=1):
        lines.append(
            "| {idx} | {model} | {weighted:.6f} | {macro:.6f} | {active:.2%} | {h1:.6f} | {h5:.6f} | {h20:.6f} | {h30:.6f} |".format(
                idx=idx,
                model=row["model"],
                weighted=safe_float(row["rankic_weighted"]),
                macro=safe_float(row["rankic_macro"]),
                active=safe_float(row.get("guard_active_rate", np.nan)),
                h1=safe_float(row.get("h1_rankic_mean", np.nan)),
                h5=safe_float(row.get("h5_rankic_mean", np.nan)),
                h20=safe_float(row.get("h20_rankic_mean", np.nan)),
                h30=safe_float(row.get("h30_rankic_mean", np.nan)),
            )
        )
    lines.extend(
        [
            "",
            "## Selected Test Result",
            "",
            "| selected model | weighted | macro | active | h1 | h5 | h20 | h30 |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
            "| {model} | {weighted:.6f} | {macro:.6f} | {active:.2%} | {h1:.6f} | {h5:.6f} | {h20:.6f} | {h30:.6f} |".format(
                model=selected.get("model", ""),
                weighted=safe_float(selected.get("rankic_weighted", np.nan)),
                macro=safe_float(selected.get("rankic_macro", np.nan)),
                active=safe_float(selected.get("guard_active_rate", np.nan)),
                h1=safe_float(selected.get("h1_rankic_mean", np.nan)),
                h5=safe_float(selected.get("h5_rankic_mean", np.nan)),
                h20=safe_float(selected.get("h20_rankic_mean", np.nan)),
                h30=safe_float(selected.get("h30_rankic_mean", np.nan)),
            ),
            "",
            "## Test Baselines",
            "",
            "| model | weighted | macro | active | h1 | h5 | h20 | h30 |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    baseline_models = ["short_only", "long_only", "global_gate", "horizon_gate", selected.get("model", "")]
    for row in test_summary[test_summary["model"].isin(baseline_models)].drop_duplicates("model").sort_values("rankic_weighted", ascending=False).to_dict("records"):
        lines.append(
            "| {model} | {weighted:.6f} | {macro:.6f} | {active:.2%} | {h1:.6f} | {h5:.6f} | {h20:.6f} | {h30:.6f} |".format(
                model=row["model"],
                weighted=safe_float(row["rankic_weighted"]),
                macro=safe_float(row["rankic_macro"]),
                active=safe_float(row.get("guard_active_rate", np.nan)),
                h1=safe_float(row.get("h1_rankic_mean", np.nan)),
                h5=safe_float(row.get("h5_rankic_mean", np.nan)),
                h20=safe_float(row.get("h20_rankic_mean", np.nan)),
                h30=safe_float(row.get("h30_rankic_mean", np.nan)),
            )
        )
    lines.extend(
        [
            "",
            "## Half-year Slices",
            "",
            "| slice | model | weighted | macro | h1 | h5 | h20 | h30 |",
            "|---|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for row in slices.to_dict("records"):
        lines.append(
            "| {slice} | {model} | {weighted:.6f} | {macro:.6f} | {h1:.6f} | {h5:.6f} | {h20:.6f} | {h30:.6f} |".format(
                slice=row["test_slice"],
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
            "Interpretation:",
            "- If the selected guard loses to short_only in recent slices, the guard is not ready for deployment even if the all-test average improves.",
            "- A useful guard should preserve P58.1's all-test lift while reducing the 2026H1 drawdown versus short_only.",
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
    val = add_base_predictions(val, val, selection, args.global_candidate)
    test = add_base_predictions(test, val, selection, args.global_candidate)
    horizons = sorted(int(value) for value in test["horizon"].unique())
    weights_by_horizon = {
        horizon: float(args.horizon_score_weights[idx])
        for idx, horizon in enumerate(horizons)
        if idx < len(args.horizon_score_weights)
    }
    val_summary, test_summary, selected_test, rankic = evaluate_guard_candidates(val, test, args, weights_by_horizon)
    selected_label = str(val_summary.iloc[0]["model"])
    rankic = rankic[rankic["model"].isin(["short_only", "long_only", "global_gate", "horizon_gate", selected_label])].copy()
    slices = summarize_slices(rankic, weights_by_horizon)

    metrics_dir = PROJECT_ROOT / "results" / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    prefix = args.output_prefix
    val_path = metrics_dir / f"{prefix}_val_candidates.csv"
    test_path = metrics_dir / f"{prefix}_test_candidates.csv"
    selected_path = metrics_dir / f"{prefix}_selected_test.csv"
    rankic_path = metrics_dir / f"{prefix}_rankic_by_date.csv"
    slices_path = metrics_dir / f"{prefix}_slice_summary.csv"
    report_path = metrics_dir / f"{prefix}_report.md"
    val_summary.to_csv(val_path, index=False)
    test_summary.to_csv(test_path, index=False)
    selected_test.to_csv(selected_path, index=False)
    rankic.to_csv(rankic_path, index=False)
    slices.to_csv(slices_path, index=False)
    write_report(report_path, val_summary, test_summary, selected_test, slices)
    print(f"wrote {val_path}")
    print(f"wrote {test_path}")
    print(f"wrote {selected_path}")
    print(f"wrote {rankic_path}")
    print(f"wrote {slices_path}")
    print(f"wrote {report_path}")
    print("selected", selected_label)
    print(test_summary[test_summary["model"].isin(["short_only", "long_only", "global_gate", "horizon_gate", selected_label])].sort_values("rankic_weighted", ascending=False).to_string(index=False))


if __name__ == "__main__":
    main()
