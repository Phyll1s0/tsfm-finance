from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from train_p66_reversal_residual_adapter import (
    DEFAULT_FEATURE_MODELS,
    PROJECT_ROOT,
    build_panel,
    coefficient_table,
    fmt,
    load_directions,
    predict_residual,
    safe_name,
    score_model_on_dates,
    summarize,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="P67 dual-reversal blocked-validation residual adapter.")
    parser.add_argument(
        "--directions",
        default=str(
            PROJECT_ROOT
            / "results"
            / "metrics"
            / "p64_all_a_300_h12_n24_same_window_leaderboard_directions.csv"
        ),
    )
    parser.add_argument("--long-base-model", default="reversal_40")
    parser.add_argument("--short-base-model", default="reversal_5")
    parser.add_argument("--feature-model", action="append", default=[])
    parser.add_argument("--mix-weights", type=float, nargs="+", default=[0.0, 0.25, 0.5, 0.75, 1.0])
    parser.add_argument("--alphas", type=float, nargs="+", default=[0.1, 1.0, 10.0, 100.0, 1000.0])
    parser.add_argument("--shrinks", type=float, nargs="+", default=[0.0, 0.25, 0.5, 0.75, 1.0, 1.25])
    parser.add_argument("--pretest-window-count", type=int, default=13)
    parser.add_argument("--min-assets", type=int, default=250)
    parser.add_argument("--long-short-fraction", type=float, default=0.2)
    parser.add_argument("--output-prefix", default="p67_dual_reversal_blocked_adapter")
    return parser.parse_args()


def rank_ic(frame: pd.DataFrame) -> float:
    clean = frame.dropna(subset=["true_return", "pred_return"])
    if clean["true_return"].nunique(dropna=True) < 2 or clean["pred_return"].nunique(dropna=True) < 2:
        return float("nan")
    return float(clean["true_return"].rank(method="average").corr(clean["pred_return"].rank(method="average")))


def valid_dates_from_panel(panel: pd.DataFrame) -> list[str]:
    return sorted(panel["target_end"].unique())


def build_blocked_folds(pretest_dates: list[str]) -> list[dict[str, object]]:
    if len(pretest_dates) < 10:
        raise RuntimeError("Need at least 10 pretest windows for blocked validation.")
    cut_points = [5, 8, 10]
    folds: list[dict[str, object]] = []
    for fold_idx, train_end in enumerate(cut_points, start=1):
        if train_end >= len(pretest_dates):
            continue
        next_train_end = cut_points[fold_idx] if fold_idx < len(cut_points) else len(pretest_dates)
        val_dates = pretest_dates[train_end:next_train_end]
        if not val_dates:
            continue
        folds.append(
            {
                "fold": f"fold{fold_idx}",
                "train_dates": pretest_dates[:train_end],
                "val_dates": val_dates,
            }
        )
    return folds


def add_dual_base(panel: pd.DataFrame, short_col: str, mix_weight: float) -> pd.DataFrame:
    out = panel.copy()
    out["dual_base_score"] = (1.0 - float(mix_weight)) * out["base_rank_score"] + float(mix_weight) * out[short_col]
    out["abs_dual_base_score"] = out["dual_base_score"].abs()
    out["dual_base_score_sq"] = out["dual_base_score"] ** 2
    out["short_minus_long_reversal"] = out[short_col] - out["base_rank_score"]
    out["residual_target"] = out["true_rank"] - out["dual_base_score"]
    return out


def p67_feature_cols(base_feature_cols: list[str]) -> list[str]:
    extra = ["dual_base_score", "abs_dual_base_score", "dual_base_score_sq", "short_minus_long_reversal"]
    return list(dict.fromkeys(base_feature_cols + extra))


def make_directions(panel: pd.DataFrame, residual_pred: np.ndarray, shrink: float, model_name: str) -> pd.DataFrame:
    out = panel[["symbol", "window_id", "context_end", "target_end", "split", "true_return"]].copy()
    out["model"] = model_name
    out["residual_pred"] = residual_pred
    out["residual_shrink"] = float(shrink)
    out["pred_return"] = panel["dual_base_score"].to_numpy(dtype=float) + float(shrink) * residual_pred
    return out[
        [
            "symbol",
            "window_id",
            "context_end",
            "target_end",
            "split",
            "model",
            "true_return",
            "pred_return",
            "residual_pred",
            "residual_shrink",
        ]
    ]


def make_base_directions(panel: pd.DataFrame, score_col: str, model_name: str) -> pd.DataFrame:
    out = panel[["symbol", "window_id", "context_end", "target_end", "split", "true_return"]].copy()
    out["model"] = model_name
    out["pred_return"] = panel[score_col].to_numpy(dtype=float)
    return out[["symbol", "window_id", "context_end", "target_end", "split", "model", "true_return", "pred_return"]]


def evaluate_grid(
    panel: pd.DataFrame,
    feature_cols: list[str],
    folds: list[dict[str, object]],
    mix_weights: list[float],
    alphas: list[float],
    shrinks: list[float],
    short_col: str,
    fraction: float,
    min_assets: int,
) -> pd.DataFrame:
    all_dirs: list[pd.DataFrame] = []
    for mix_weight in mix_weights:
        mixed_panel = add_dual_base(panel, short_col, mix_weight)
        use_features = p67_feature_cols(feature_cols)
        for alpha in alphas:
            for fold in folds:
                train = mixed_panel[mixed_panel["target_end"].isin(fold["train_dates"])].copy()
                val = mixed_panel[mixed_panel["target_end"].isin(fold["val_dates"])].copy()
                residual_pred, _, _, _ = predict_residual(train, val, use_features, alpha)
                for shrink in shrinks:
                    model_name = f"p67_grid_mix{mix_weight:g}_alpha{alpha:g}_shrink{shrink:g}"
                    dirs = make_directions(val, residual_pred, shrink, model_name)
                    dirs["split"] = "blocked_val"
                    dirs["fold"] = str(fold["fold"])
                    all_dirs.append(dirs)
    grid_dirs = pd.concat(all_dirs, ignore_index=True)
    _, summary = summarize(grid_dirs, fraction, min_assets)
    summary["mix_weight"] = summary["model"].str.extract(r"mix([-+0-9.eE]+)_alpha")[0].astype(float)
    summary["alpha"] = summary["model"].str.extract(r"alpha([-+0-9.eE]+)_shrink")[0].astype(float)
    summary["shrink"] = summary["model"].str.extract(r"shrink([-+0-9.eE]+)$")[0].astype(float)
    return summary


def select_config(grid_summary: pd.DataFrame) -> pd.Series:
    rows = grid_summary[grid_summary["split"] == "blocked_val"].copy()
    if rows.empty:
        raise RuntimeError("No blocked validation rows.")
    return rows.sort_values(
        ["mean_rank_ic", "mean_long_short_spread", "positive_rank_ic_rate", "mix_weight", "alpha", "shrink"],
        ascending=[False, False, False, True, True, True],
    ).iloc[0]


def add_pretest_test_split(panel: pd.DataFrame, pretest_count: int) -> tuple[pd.DataFrame, dict[str, str], list[str], list[str]]:
    dates = valid_dates_from_panel(panel)
    if len(dates) <= pretest_count:
        raise RuntimeError(f"Need more dates than pretest_count. got={len(dates)} pretest={pretest_count}")
    pretest_dates = dates[:pretest_count]
    test_dates = dates[pretest_count:]
    split_by_date = {date: "pretest" for date in pretest_dates}
    split_by_date.update({date: "test" for date in test_dates})
    out = panel.copy()
    out["split"] = out["target_end"].map(split_by_date)
    return out, split_by_date, pretest_dates, test_dates


def write_report(
    path: Path,
    args: argparse.Namespace,
    locked: pd.Series,
    folds: list[dict[str, object]],
    pretest_dates: list[str],
    test_dates: list[str],
    compare_summary: pd.DataFrame,
    grid_summary: pd.DataFrame,
    coefficients: pd.DataFrame,
) -> None:
    test_rows = compare_summary[compare_summary["split"] == "test"].copy()
    p67_test = test_rows[test_rows["model"] == "p67_blocked_locked_dual_reversal_adapter"]
    rev5_test = test_rows[test_rows["model"] == args.short_base_model]
    rev40_test = test_rows[test_rows["model"] == args.long_base_model]
    p67_rankic = float(p67_test.iloc[0]["mean_rank_ic"]) if not p67_test.empty else np.nan
    rev5_rankic = float(rev5_test.iloc[0]["mean_rank_ic"]) if not rev5_test.empty else np.nan
    rev40_rankic = float(rev40_test.iloc[0]["mean_rank_ic"]) if not rev40_test.empty else np.nan
    verdict = "positive" if np.isfinite(p67_rankic) and p67_rankic > max(rev5_rankic, rev40_rankic) else "mixed"
    lines = [
        "# P67 Dual-Reversal Blocked Adapter",
        "",
        "P67 tests whether the h12 model can learn when to use short reversal and when to use long reversal.",
        "",
        "Formula:",
        "",
        "```text",
        "base_score     = (1 - mix) * rank(reversal_40) + mix * rank(reversal_5)",
        "residual_label = rank(true_h12_return) - base_score",
        "final_score    = base_score + shrink * ridge_residual(features)",
        "```",
        "",
        "Blocked validation uses only the first pretest windows; the final test windows are untouched until the locked config is selected.",
        "",
        "## Split",
        "",
        f"- pretest windows: {len(pretest_dates)}, {', '.join(pretest_dates)}",
        f"- test windows: {len(test_dates)}, {', '.join(test_dates)}",
        "",
        "Blocked folds:",
        "",
    ]
    for fold in folds:
        lines.append(
            f"- {fold['fold']}: train {len(fold['train_dates'])} windows through {fold['train_dates'][-1]}, "
            f"validate {', '.join(fold['val_dates'])}"
        )
    lines.extend(
        [
            "",
            "## Locked Config",
            "",
            f"- mix_weight toward reversal_5: {fmt(float(locked['mix_weight']))}",
            f"- alpha: {fmt(float(locked['alpha']))}",
            f"- shrink: {fmt(float(locked['shrink']))}",
            f"- blocked validation RankIC: {fmt(float(locked['mean_rank_ic']))}",
            f"- test RankIC: {fmt(p67_rankic)}",
            f"- test delta vs reversal_5: {fmt(p67_rankic - rev5_rankic)}",
            f"- test delta vs reversal_40: {fmt(p67_rankic - rev40_rankic)}",
            f"- verdict: `{verdict}`",
            "",
            "## Same-Test Comparison",
            "",
            "| split | model | windows | mean RankIC | positive rate | RankIC IR | long-short |",
            "|---|---|---:|---:|---:|---:|---:|",
        ]
    )
    for row in compare_summary.sort_values(["split", "mean_rank_ic"], ascending=[True, False]).to_dict("records"):
        lines.append(
            "| {split} | {model} | {windows} | {rankic} | {pos} | {ir} | {spread} |".format(
                split=row["split"],
                model=row["model"],
                windows=int(row["window_count"]),
                rankic=fmt(row["mean_rank_ic"]),
                pos=f"{float(row['positive_rank_ic_rate']):.2%}" if pd.notna(row["positive_rank_ic_rate"]) else "n/a",
                ir=fmt(row["rank_ic_ir"]),
                spread=fmt(row["mean_long_short_spread"]),
            )
        )
    lines.extend(
        [
            "",
            "## Blocked Validation Grid Top Rows",
            "",
            "| mix | alpha | shrink | blocked-val RankIC | long-short |",
            "|---:|---:|---:|---:|---:|",
        ]
    )
    top_grid = grid_summary.sort_values(["mean_rank_ic", "mean_long_short_spread"], ascending=[False, False]).head(20)
    for row in top_grid.to_dict("records"):
        lines.append(
            f"| {fmt(row['mix_weight'])} | {fmt(row['alpha'])} | {fmt(row['shrink'])} | "
            f"{fmt(row['mean_rank_ic'])} | {fmt(row['mean_long_short_spread'])} |"
        )
    lines.extend(
        [
            "",
            "## Largest Coefficients",
            "",
            "| feature | coefficient |",
            "|---|---:|",
        ]
    )
    for row in coefficients.head(20).to_dict("records"):
        lines.append(f"| {row['feature']} | {fmt(row['coefficient'])} |")
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    raw = load_directions(Path(args.directions))
    feature_models = args.feature_model or DEFAULT_FEATURE_MODELS
    if args.short_base_model not in feature_models:
        feature_models = [args.short_base_model] + feature_models
    panel, feature_cols, feature_metadata = build_panel(
        raw,
        args.long_base_model,
        feature_models,
        args.min_assets,
        train_count=8,
        val_count=5,
    )
    short_col = f"{safe_name(args.short_base_model)}_rank_score"
    if short_col not in panel.columns:
        raise RuntimeError(f"Short base score column missing: {short_col}")
    panel, split_by_date, pretest_dates, test_dates = add_pretest_test_split(panel, args.pretest_window_count)
    folds = build_blocked_folds(pretest_dates)

    grid_summary = evaluate_grid(
        panel[panel["target_end"].isin(pretest_dates)].copy(),
        feature_cols,
        folds,
        args.mix_weights,
        args.alphas,
        args.shrinks,
        short_col,
        args.long_short_fraction,
        args.min_assets,
    )
    locked = select_config(grid_summary)
    mix_weight = float(locked["mix_weight"])
    alpha = float(locked["alpha"])
    shrink = float(locked["shrink"])

    mixed_panel = add_dual_base(panel, short_col, mix_weight)
    use_features = p67_feature_cols(feature_cols)
    pretest = mixed_panel[mixed_panel["target_end"].isin(pretest_dates)].copy()
    residual_pred, beta, _, _ = predict_residual(pretest, mixed_panel, use_features, alpha)
    p67_dirs = make_directions(mixed_panel, residual_pred, shrink, "p67_blocked_locked_dual_reversal_adapter")
    base_dirs = make_base_directions(mixed_panel, "dual_base_score", "p67_locked_dual_reversal_base_only")

    compare_models = [
        args.short_base_model,
        args.long_base_model,
        "NeoQuasar/Kronos-small",
        "NeoQuasar/Kronos-base",
        "p63_kline_ridge_h12",
        "p63_dlinear_h12",
        "p63_patchtst_tiny_seed2026",
    ]
    baseline_dirs = score_model_on_dates(raw, split_by_date, compare_models)
    compare_dirs = pd.concat([baseline_dirs, base_dirs, p67_dirs], ignore_index=True)
    compare_by_window, compare_summary = summarize(compare_dirs, args.long_short_fraction, args.min_assets)
    coefficients = coefficient_table(beta, use_features)

    metrics_dir = PROJECT_ROOT / "results" / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    prefix = args.output_prefix
    paths = {
        "feature_metadata": metrics_dir / f"{prefix}_feature_metadata.csv",
        "grid_summary": metrics_dir / f"{prefix}_grid_summary.csv",
        "locked_directions": metrics_dir / f"{prefix}_locked_directions.csv",
        "base_directions": metrics_dir / f"{prefix}_base_directions.csv",
        "compare_by_window": metrics_dir / f"{prefix}_compare_by_window.csv",
        "compare_summary": metrics_dir / f"{prefix}_compare_summary.csv",
        "coefficients": metrics_dir / f"{prefix}_coefficients.csv",
        "report": metrics_dir / f"{prefix}_report.md",
    }
    feature_metadata.to_csv(paths["feature_metadata"], index=False)
    grid_summary.to_csv(paths["grid_summary"], index=False)
    p67_dirs.to_csv(paths["locked_directions"], index=False)
    base_dirs.to_csv(paths["base_directions"], index=False)
    compare_by_window.to_csv(paths["compare_by_window"], index=False)
    compare_summary.to_csv(paths["compare_summary"], index=False)
    coefficients.to_csv(paths["coefficients"], index=False)
    write_report(paths["report"], args, locked, folds, pretest_dates, test_dates, compare_summary, grid_summary, coefficients)

    for path in paths.values():
        print(f"wrote {path}")
    print(compare_summary.sort_values(["split", "mean_rank_ic"], ascending=[True, False]).to_string(index=False))


if __name__ == "__main__":
    main()
