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
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from tsfm_finance.data.features import finlite_feature_columns

from evaluate_p56_volatility_residual_calibration import (
    add_calibrated_predictions,
    build_eval_frame,
    choose_ridge_alpha,
    clean_features,
    mae_np,
    r2_score_np,
    safe_float,
    spearman_np,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="P56.4f validation-selected regime gate for volatility calibration."
    )
    parser.add_argument(
        "--features",
        default=str(PROJECT_ROOT / "data" / "processed" / "p51_all_a_300_features_h5_h20_h30.csv"),
    )
    parser.add_argument(
        "--transformer-directions",
        default=str(
            PROJECT_ROOT
            / "results"
            / "metrics"
            / "p56b_p51_all_a_300_volonly_patch_transformer_cuda_directions.csv"
        ),
    )
    parser.add_argument("--horizons", type=int, nargs="+", default=[5, 20, 30])
    parser.add_argument("--ridge-alphas", type=float, nargs="+", default=[0.1, 1.0, 10.0, 100.0, 300.0])
    parser.add_argument("--stack-alphas", type=float, nargs="+", default=[0.01, 0.1, 1.0, 10.0])
    parser.add_argument("--quantiles", type=float, nargs="+", default=[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9])
    parser.add_argument("--min-assets-per-date", type=int, default=20)
    parser.add_argument("--output-prefix", default="p56f_volatility_regime_gate")
    return parser.parse_args()


def slice_label(date: pd.Timestamp) -> str:
    return f"{int(date.year)}H1" if int(date.month) <= 6 else f"{int(date.year)}H2"


def add_test_slice(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    dates = pd.to_datetime(out["origin_date"], errors="coerce")
    out["test_slice"] = [slice_label(date) for date in dates]
    return out


def date_mean_mae(frame: pd.DataFrame, pred: np.ndarray) -> float:
    data = frame[["origin_date", "true_volatility"]].copy()
    data["pred"] = pred
    data = data.replace([np.inf, -np.inf], np.nan).dropna()
    if data.empty:
        return float("nan")
    rows = []
    for _, group in data.groupby("origin_date", sort=False):
        rows.append(mae_np(group["true_volatility"].to_numpy(dtype=float), group["pred"].to_numpy(dtype=float)))
    return float(np.mean(rows)) if rows else float("nan")


def metric_row(
    frame: pd.DataFrame,
    split: str,
    horizon: int,
    model: str,
    pred_col: str,
    stack_flag_col: str | None,
    selection_score: float,
    note: str,
) -> dict[str, object]:
    data = frame[["origin_date", "symbol", "true_volatility", pred_col]].copy()
    if stack_flag_col is not None and stack_flag_col in frame.columns:
        data[stack_flag_col] = frame[stack_flag_col]
    data = data.replace([np.inf, -np.inf], np.nan).dropna(subset=["true_volatility", pred_col])
    y_true = data["true_volatility"].to_numpy(dtype=float)
    y_pred = data[pred_col].to_numpy(dtype=float)
    by_date = []
    for origin_date, group in data.groupby("origin_date", sort=False):
        if len(group) < 2:
            continue
        by_date.append(
            {
                "origin_date": origin_date,
                "date_mae": mae_np(
                    group["true_volatility"].to_numpy(dtype=float),
                    group[pred_col].to_numpy(dtype=float),
                ),
                "date_spearman": spearman_np(
                    group["true_volatility"].to_numpy(dtype=float),
                    group[pred_col].to_numpy(dtype=float),
                ),
                "asset_count": int(len(group)),
            }
        )
    by_date_frame = pd.DataFrame(by_date)
    stack_share = float(data[stack_flag_col].mean()) if stack_flag_col is not None and stack_flag_col in data else float("nan")
    return {
        "split": split,
        "horizon": int(horizon),
        "model": model,
        "selection_score": selection_score,
        "mae": mae_np(y_true, y_pred),
        "rmse": float(np.sqrt(np.mean((y_true - y_pred) ** 2))) if len(data) else float("nan"),
        "r2": r2_score_np(y_true, y_pred),
        "spearman": spearman_np(y_true, y_pred),
        "date_mean_mae": float(by_date_frame["date_mae"].mean()) if not by_date_frame.empty else float("nan"),
        "date_mean_spearman": float(by_date_frame["date_spearman"].mean()) if not by_date_frame.empty else float("nan"),
        "stack_share": stack_share,
        "sample_count": int(len(data)),
        "date_count": int(by_date_frame["origin_date"].nunique()) if not by_date_frame.empty else 0,
        "mean_asset_count": float(by_date_frame["asset_count"].mean()) if not by_date_frame.empty else float("nan"),
        "note": note,
    }


def prepare_gate_features(frame: pd.DataFrame, base_col: str) -> pd.DataFrame:
    out = frame.copy()
    out["pred_ridge_base_for_gate"] = pd.to_numeric(out[base_col], errors="coerce")
    out["pred_stack_for_gate"] = pd.to_numeric(out["pred_val_linear_stack"], errors="coerce")
    out["stack_minus_ridge"] = out["pred_stack_for_gate"] - out["pred_ridge_base_for_gate"]
    out["abs_stack_minus_ridge"] = out["stack_minus_ridge"].abs()
    out["rel_abs_stack_minus_ridge"] = out["abs_stack_minus_ridge"] / (out["pred_ridge_base_for_gate"].abs() + 1e-6)
    out["transformer_minus_ridge"] = pd.to_numeric(out["pred_transformer_vol"], errors="coerce") - out["pred_ridge_base_for_gate"]
    out["abs_transformer_minus_ridge"] = out["transformer_minus_ridge"].abs()
    if "realized_vol_20" in out.columns:
        out["recent_vol_scaled"] = pd.to_numeric(out["realized_vol_20"], errors="coerce")
    else:
        out["recent_vol_scaled"] = np.nan
    return out


def candidate_gate_features(frame: pd.DataFrame) -> list[str]:
    candidates = [
        "abs_stack_minus_ridge",
        "rel_abs_stack_minus_ridge",
        "abs_transformer_minus_ridge",
        "recent_vol_scaled",
        "kline_volatility_regime_60",
        "market_realized_vol_20",
        "regional_market_realized_vol_20",
        "theme_market_realized_vol_20",
        "volume_z_20",
        "kline_return_abs",
    ]
    return [col for col in candidates if col in frame.columns and pd.to_numeric(frame[col], errors="coerce").notna().sum() > 50]


def apply_gate(frame: pd.DataFrame, feature: str | None, direction: str, threshold: float) -> tuple[np.ndarray, np.ndarray]:
    ridge = frame["pred_ridge_base_for_gate"].to_numpy(dtype=float)
    stack = frame["pred_stack_for_gate"].to_numpy(dtype=float)
    if feature is None:
        use_stack = np.ones(len(frame), dtype=bool) if direction == "always_stack" else np.zeros(len(frame), dtype=bool)
    else:
        values = pd.to_numeric(frame[feature], errors="coerce").to_numpy(dtype=float)
        valid = np.isfinite(values)
        if direction == "le":
            use_stack = valid & (values <= threshold)
        elif direction == "ge":
            use_stack = valid & (values >= threshold)
        else:
            raise ValueError(f"unsupported gate direction: {direction}")
    pred = np.where(use_stack, stack, ridge)
    pred = np.clip(pred, a_min=0.0, a_max=None)
    return pred, use_stack


def choose_gate(
    val: pd.DataFrame,
    quantiles: list[float],
) -> tuple[dict[str, object], pd.DataFrame]:
    rows: list[dict[str, object]] = []
    baseline_specs = [
        {"feature": None, "direction": "always_ridge", "threshold": float("nan"), "label": "always_ridge"},
        {"feature": None, "direction": "always_stack", "threshold": float("nan"), "label": "always_stack"},
    ]
    for spec in baseline_specs:
        pred, use_stack = apply_gate(val, spec["feature"], spec["direction"], spec["threshold"])
        rows.append(
            {
                **spec,
                "val_mae": mae_np(val["true_volatility"].to_numpy(dtype=float), pred),
                "val_date_mean_mae": date_mean_mae(val, pred),
                "val_spearman": spearman_np(val["true_volatility"].to_numpy(dtype=float), pred),
                "stack_share": float(use_stack.mean()) if len(use_stack) else float("nan"),
            }
        )
    for feature in candidate_gate_features(val):
        values = pd.to_numeric(val[feature], errors="coerce")
        thresholds = sorted(
            {
                float(values.quantile(q))
                for q in quantiles
                if np.isfinite(values.quantile(q))
            }
        )
        for threshold in thresholds:
            for direction in ["le", "ge"]:
                pred, use_stack = apply_gate(val, feature, direction, threshold)
                rows.append(
                    {
                        "feature": feature,
                        "direction": direction,
                        "threshold": threshold,
                        "label": f"stack_if_{feature}_{direction}_{threshold:.6g}",
                        "val_mae": mae_np(val["true_volatility"].to_numpy(dtype=float), pred),
                        "val_date_mean_mae": date_mean_mae(val, pred),
                        "val_spearman": spearman_np(val["true_volatility"].to_numpy(dtype=float), pred),
                        "stack_share": float(use_stack.mean()) if len(use_stack) else float("nan"),
                    }
                )
    table = pd.DataFrame(rows).sort_values(["val_date_mean_mae", "val_mae", "label"], ascending=True)
    best = table.iloc[0].to_dict()
    return best, table


def add_lifts(summary: pd.DataFrame) -> pd.DataFrame:
    if summary.empty:
        return summary
    rows: list[dict[str, object]] = []
    for horizon, group in summary.groupby("horizon", sort=True):
        ridge = group[group["model"] == "ridge_kline_vol_final"]
        stack = group[group["model"] == "val_linear_stack"]
        gated = group[group["model"] == "regime_gated_stack"]
        if ridge.empty or gated.empty:
            continue
        ridge_row = ridge.iloc[0]
        stack_row = stack.iloc[0] if not stack.empty else None
        gated_row = gated.iloc[0]
        row = {
            "horizon": int(horizon),
            "gated_mae": float(gated_row["mae"]),
            "ridge_mae": float(ridge_row["mae"]),
            "gated_mae_lift_vs_ridge": float(ridge_row["mae"] - gated_row["mae"]),
            "gated_spearman_lift_vs_ridge": float(gated_row["spearman"] - ridge_row["spearman"]),
            "gated_stack_share": float(gated_row["stack_share"]),
        }
        if stack_row is not None:
            row["stack_mae"] = float(stack_row["mae"])
            row["gated_mae_lift_vs_stack"] = float(stack_row["mae"] - gated_row["mae"])
            row["gated_spearman_lift_vs_stack"] = float(gated_row["spearman"] - stack_row["spearman"])
        rows.append(row)
    return pd.DataFrame(rows)


def slice_lifts(slice_summary: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for (horizon, test_slice), group in slice_summary.groupby(["horizon", "test_slice"], sort=True):
        ridge = group[group["model"] == "ridge_kline_vol_final"]
        stack = group[group["model"] == "val_linear_stack"]
        gated = group[group["model"] == "regime_gated_stack"]
        if ridge.empty or gated.empty:
            continue
        ridge_row = ridge.iloc[0]
        stack_row = stack.iloc[0] if not stack.empty else None
        gated_row = gated.iloc[0]
        row = {
            "horizon": int(horizon),
            "test_slice": test_slice,
            "gated_mae": float(gated_row["mae"]),
            "ridge_mae": float(ridge_row["mae"]),
            "gated_mae_lift_vs_ridge": float(ridge_row["mae"] - gated_row["mae"]),
            "gated_spearman": float(gated_row["spearman"]),
            "ridge_spearman": float(ridge_row["spearman"]),
            "gated_spearman_lift_vs_ridge": float(gated_row["spearman"] - ridge_row["spearman"]),
            "gated_stack_share": float(gated_row["stack_share"]),
            "date_count": int(gated_row["date_count"]),
            "sample_count": int(gated_row["sample_count"]),
            "beats_ridge_mae": bool(float(gated_row["mae"]) < float(ridge_row["mae"])),
        }
        if stack_row is not None:
            row["stack_mae"] = float(stack_row["mae"])
            row["gated_mae_lift_vs_stack"] = float(stack_row["mae"] - gated_row["mae"])
        rows.append(row)
    return pd.DataFrame(rows)


def write_report(
    path: Path,
    summary: pd.DataFrame,
    lifts: pd.DataFrame,
    slices: pd.DataFrame,
    gates: pd.DataFrame,
    candidates: pd.DataFrame,
) -> None:
    lines = [
        "# P56.4f Regime-Gated Volatility Calibration",
        "",
        "This experiment chooses a simple gate on validation only, then freezes it on the test split. The gate either uses the Ridge-base stack or falls back to Ridge.",
        "",
        "## Aggregate Test Lifts",
        "",
        "| horizon | Ridge MAE | stack MAE | gated MAE | gated lift vs Ridge | gated lift vs stack | stack share | Spearman lift vs Ridge |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in lifts.sort_values("horizon").to_dict("records"):
        lines.append(
            "| {horizon} | {ridge:.6f} | {stack:.6f} | {gated:.6f} | {lift_r:.6f} | {lift_s:.6f} | {share:.3f} | {sp:.6f} |".format(
                horizon=int(row["horizon"]),
                ridge=safe_float(row["ridge_mae"]),
                stack=safe_float(row.get("stack_mae", np.nan)),
                gated=safe_float(row["gated_mae"]),
                lift_r=safe_float(row["gated_mae_lift_vs_ridge"]),
                lift_s=safe_float(row.get("gated_mae_lift_vs_stack", np.nan)),
                share=safe_float(row["gated_stack_share"]),
                sp=safe_float(row["gated_spearman_lift_vs_ridge"]),
            )
        )
    lines.extend(
        [
            "",
            "## Selected Gates",
            "",
            "| horizon | label | feature | direction | threshold | val date MAE | val MAE | stack share |",
            "|---:|---|---|---|---:|---:|---:|---:|",
        ]
    )
    for row in gates.sort_values("horizon").to_dict("records"):
        lines.append(
            "| {horizon} | {label} | {feature} | {direction} | {threshold:.6f} | {date_mae:.6f} | {mae:.6f} | {share:.3f} |".format(
                horizon=int(row["horizon"]),
                label=row["label"],
                feature=row["feature"],
                direction=row["direction"],
                threshold=safe_float(row["threshold"]),
                date_mae=safe_float(row["val_date_mean_mae"]),
                mae=safe_float(row["val_mae"]),
                share=safe_float(row["stack_share"]),
            )
        )
    lines.extend(
        [
            "",
            "## Half-Year Slice Lifts",
            "",
            "| horizon | slice | gated MAE | Ridge MAE | stack MAE | lift vs Ridge | lift vs stack | stack share | dates |",
            "|---:|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for row in slices.sort_values(["horizon", "test_slice"]).to_dict("records"):
        lines.append(
            "| {horizon} | {slice} | {gated:.6f} | {ridge:.6f} | {stack:.6f} | {lift_r:.6f} | {lift_s:.6f} | {share:.3f} | {dates} |".format(
                horizon=int(row["horizon"]),
                slice=row["test_slice"],
                gated=safe_float(row["gated_mae"]),
                ridge=safe_float(row["ridge_mae"]),
                stack=safe_float(row.get("stack_mae", np.nan)),
                lift_r=safe_float(row["gated_mae_lift_vs_ridge"]),
                lift_s=safe_float(row.get("gated_mae_lift_vs_stack", np.nan)),
                share=safe_float(row["gated_stack_share"]),
                dates=int(row["date_count"]),
            )
        )
    lines.extend(
        [
            "",
            "## Top Validation Candidates",
            "",
            "| horizon | rank | label | val date MAE | val MAE | stack share |",
            "|---:|---:|---|---:|---:|---:|",
        ]
    )
    top_candidates = candidates.sort_values(["horizon", "val_date_mean_mae", "val_mae"]).groupby("horizon").head(5)
    for _, row in top_candidates.iterrows():
        rank = int(
            candidates[candidates["horizon"] == row["horizon"]]
            .sort_values(["val_date_mean_mae", "val_mae"])
            .reset_index(drop=True)
            .index[
                candidates[candidates["horizon"] == row["horizon"]]
                .sort_values(["val_date_mean_mae", "val_mae"])["label"]
                .reset_index(drop=True)
                == row["label"]
            ][0]
            + 1
        )
        lines.append(
            "| {horizon} | {rank} | {label} | {date_mae:.6f} | {mae:.6f} | {share:.3f} |".format(
                horizon=int(row["horizon"]),
                rank=rank,
                label=row["label"],
                date_mae=safe_float(row["val_date_mean_mae"]),
                mae=safe_float(row["val_mae"]),
                share=safe_float(row["stack_share"]),
            )
        )
    lines.extend(
        [
            "",
            "Interpretation:",
            "- Positive lift vs Ridge means the gate keeps the volatility calibration useful.",
            "- Positive lift vs stack means the gate actually improves over unconditional stack; otherwise it is mainly an explanatory regime audit.",
            "- A very high or very low stack share means validation preferred an almost unconditional model, so the gate should not be oversold as a separate model.",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    features = pd.read_csv(args.features)
    features["symbol"] = features["symbol"].astype(str)
    features["date"] = pd.to_datetime(features["date"], errors="coerce")
    feature_cols = [col for col in finlite_feature_columns() if col in features.columns]
    if not feature_cols:
        raise ValueError("no FinLite feature columns found")
    transformer_path = Path(args.transformer_directions)

    summary_rows: list[dict[str, object]] = []
    slice_rows: list[dict[str, object]] = []
    gate_rows: list[dict[str, object]] = []
    candidate_frames: list[pd.DataFrame] = []

    for horizon in args.horizons:
        horizon = int(horizon)
        target_col = f"target_realized_vol_{horizon}"
        if target_col not in features.columns:
            print(f"skip h{horizon}: missing {target_col}")
            continue
        clean = clean_features(features, feature_cols, target_col)
        train = clean[clean["split"].astype(str) == "train"].copy()
        val = build_eval_frame(clean, transformer_path, "val", horizon, args.min_assets_per_date)
        test = build_eval_frame(clean, transformer_path, "test", horizon, args.min_assets_per_date)
        if train.empty or val.empty or test.empty:
            print(f"skip h{horizon}: empty train/val/test after alignment")
            continue

        alpha, val_ridge_mae, train_ridge = choose_ridge_alpha(
            train,
            val,
            feature_cols,
            target_col,
            [float(alpha) for alpha in args.ridge_alphas],
        )
        train_val = pd.concat([train, clean[clean["split"].astype(str) == "val"].copy()], ignore_index=True)
        final_ridge = make_pipeline(StandardScaler(), Ridge(alpha=alpha))
        final_ridge.fit(train_val[feature_cols], train_val[target_col])
        val["pred_ridge_valbase"] = np.clip(train_ridge.predict(val[feature_cols]), a_min=0.0, a_max=None)
        test["pred_ridge_final"] = np.clip(final_ridge.predict(test[feature_cols]), a_min=0.0, a_max=None)
        val, test, _ = add_calibrated_predictions(val, test, [float(alpha) for alpha in args.stack_alphas])

        val = prepare_gate_features(val, "pred_ridge_valbase")
        test = prepare_gate_features(test, "pred_ridge_final")
        best_gate, candidate_table = choose_gate(val, [float(q) for q in args.quantiles])
        candidate_table["horizon"] = horizon
        candidate_frames.append(candidate_table)
        best_gate["horizon"] = horizon
        best_gate["ridge_alpha"] = alpha
        gate_rows.append(best_gate)

        pred_gate_val, use_stack_val = apply_gate(
            val,
            best_gate["feature"] if isinstance(best_gate["feature"], str) else None,
            str(best_gate["direction"]),
            safe_float(best_gate["threshold"]),
        )
        pred_gate_test, use_stack_test = apply_gate(
            test,
            best_gate["feature"] if isinstance(best_gate["feature"], str) else None,
            str(best_gate["direction"]),
            safe_float(best_gate["threshold"]),
        )
        val["pred_regime_gated_stack"] = pred_gate_val
        val["use_stack_regime_gate"] = use_stack_val
        test["pred_regime_gated_stack"] = pred_gate_test
        test["use_stack_regime_gate"] = use_stack_test

        candidates = [
            (
                "ridge_kline_vol_final",
                "pred_ridge_final",
                None,
                val_ridge_mae,
                "Ridge K-line volatility baseline.",
            ),
            (
                "val_linear_stack",
                "pred_val_linear_stack",
                "always_stack_flag",
                mae_np(val["true_volatility"].to_numpy(dtype=float), val["pred_val_linear_stack"].to_numpy(dtype=float)),
                "Unconditional validation-trained Ridge/Transformer stack.",
            ),
            (
                "regime_gated_stack",
                "pred_regime_gated_stack",
                "use_stack_regime_gate",
                safe_float(best_gate["val_date_mean_mae"]),
                "Validation-selected regime gate between Ridge and stack.",
            ),
        ]
        test["always_stack_flag"] = True
        for model_id, pred_col, flag_col, score, note in candidates:
            summary_rows.append(metric_row(test, "test", horizon, model_id, pred_col, flag_col, float(score), note))

        sliced = add_test_slice(test)
        for test_slice, slice_frame in sliced.groupby("test_slice", sort=True):
            for model_id, pred_col, flag_col, score, note in candidates:
                row = metric_row(slice_frame, "test", horizon, model_id, pred_col, flag_col, float(score), note)
                row["test_slice"] = test_slice
                slice_rows.append(row)

    summary = pd.DataFrame(summary_rows)
    gate_choices = pd.DataFrame(gate_rows)
    candidates = pd.concat(candidate_frames, ignore_index=True) if candidate_frames else pd.DataFrame()
    aggregate_lifts = add_lifts(summary)
    slice_summary = pd.DataFrame(slice_rows)
    per_slice_lifts = slice_lifts(slice_summary)

    metrics_dir = PROJECT_ROOT / "results" / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    summary_path = metrics_dir / f"{args.output_prefix}_summary.csv"
    lifts_path = metrics_dir / f"{args.output_prefix}_lifts.csv"
    slice_summary_path = metrics_dir / f"{args.output_prefix}_slice_summary.csv"
    slice_lifts_path = metrics_dir / f"{args.output_prefix}_slice_lifts.csv"
    gates_path = metrics_dir / f"{args.output_prefix}_gates.csv"
    candidates_path = metrics_dir / f"{args.output_prefix}_candidates.csv"
    report_path = metrics_dir / f"{args.output_prefix}_report.md"
    summary.to_csv(summary_path, index=False)
    aggregate_lifts.to_csv(lifts_path, index=False)
    slice_summary.to_csv(slice_summary_path, index=False)
    per_slice_lifts.to_csv(slice_lifts_path, index=False)
    gate_choices.to_csv(gates_path, index=False)
    candidates.to_csv(candidates_path, index=False)
    write_report(report_path, summary, aggregate_lifts, per_slice_lifts, gate_choices, candidates)
    print(f"wrote {summary_path}")
    print(f"wrote {lifts_path}")
    print(f"wrote {slice_lifts_path}")
    print(f"wrote {gates_path}")
    print(f"wrote {report_path}")
    print(aggregate_lifts.to_string(index=False))


if __name__ == "__main__":
    main()
