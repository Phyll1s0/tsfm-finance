from __future__ import annotations

import argparse
import itertools
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(PROJECT_ROOT / ".cache" / "matplotlib"))

import numpy as np
import pandas as pd

SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))
SCRIPT_ROOT = PROJECT_ROOT / "scripts"
if str(SCRIPT_ROOT) not in sys.path:
    sys.path.insert(0, str(SCRIPT_ROOT))

from evaluate_p12_return_bin_classification import (
    add_return_bins,
    class_probabilities,
    choose_classifier_c,
    fit_classifier,
    probability_score,
)
from train_mid_horizon_residual_adaptation import RETURN_VOL_FEATURES, load_manifest, safe_markdown_table
from train_p9_hierarchical_theme_adapter import (
    add_hierarchical_targets,
    add_target_end_dates,
    attach_theme_buckets,
    direction_frame,
    evaluation_rows,
    fit_ridge,
    horizon_frame,
    retention_summary,
    score_metric,
    summarize_rows,
    theme_mean_zscore,
)
from train_regime_gated_residual_adapter import filter_universe
from tsfm_finance.data.features import build_financial_features, finlite_feature_columns


EXPERTS = [
    "flat_regression",
    "p12_top_minus_bottom",
    "theme_from_flat",
    "within_ranker",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="P13 low-capacity MoE: sparse router over regression, probability, theme, and within-theme experts."
    )
    parser.add_argument(
        "--data",
        default=str(PROJECT_ROOT / "data" / "processed" / "yfinance_personal_watchlist_daily_ohlcv_latest.csv"),
    )
    parser.add_argument("--manifest", default=str(PROJECT_ROOT / "configs" / "stock_universes.csv"))
    parser.add_argument("--universe", default="personal_watchlist_etf")
    parser.add_argument("--horizons", type=int, nargs="+", default=[5, 20, 30])
    parser.add_argument("--train-end", default="2021-12-31")
    parser.add_argument("--val-end", default="2023-12-31")
    parser.add_argument("--alphas", type=float, nargs="+", default=[0.01, 0.1, 1.0, 10.0, 100.0, 1000.0])
    parser.add_argument("--cs", type=float, nargs="+", default=[0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0])
    parser.add_argument("--top-fraction", type=float, default=1.0 / 3.0)
    parser.add_argument("--mixture-weights", type=float, nargs="+", default=[0.25, 0.5, 0.75])
    parser.add_argument("--complexity-penalty", type=float, default=0.002)
    parser.add_argument("--selection-mode", choices=["raw", "neutral", "balanced", "robust"], default="balanced")
    parser.add_argument(
        "--router-validation-mode",
        choices=["full", "year_stability"],
        default="full",
        help="Select router by full validation score or by the worst yearly validation score.",
    )
    parser.add_argument(
        "--allow-redundant-pairs",
        action="store_true",
        help="Allow mixtures of flat regression and theme-from-flat, which are usually redundant.",
    )
    parser.add_argument("--min-assets", type=int, default=8)
    parser.add_argument("--min-theme-assets", type=int, default=2)
    parser.add_argument("--min-themes", type=int, default=4)
    parser.add_argument("--long-short-fraction", type=float, default=0.2)
    parser.add_argument("--output-prefix", default="p13_low_capacity_moe")
    parser.add_argument("--quiet", action="store_true")
    return parser.parse_args()


def date_zscore(frame: pd.DataFrame, values: np.ndarray) -> np.ndarray:
    temp = pd.DataFrame({"date": frame["date"].to_numpy(), "value": np.asarray(values, dtype=float)})
    mean = temp.groupby("date")["value"].transform("mean")
    std = temp.groupby("date")["value"].transform(lambda x: x.std(ddof=0)).replace(0, np.nan)
    return ((temp["value"] - mean) / std).fillna(0.0).to_numpy(dtype=float)


def make_within_frame(frame: pd.DataFrame, feature_cols: list[str], min_theme_assets: int) -> tuple[pd.DataFrame, list[str]]:
    out = frame.copy()
    group = ["date", "theme_bucket"]
    counts = out.groupby(group)["symbol"].transform("count")
    means = out.groupby(group)[feature_cols].transform("mean")
    neutral = out[feature_cols] - means
    neutral_cols = [f"within__{col}" for col in feature_cols]
    neutral.columns = neutral_cols
    out = pd.concat([out.reset_index(drop=True), neutral.reset_index(drop=True)], axis=1)
    out.loc[counts.to_numpy() < min_theme_assets, neutral_cols] = np.nan
    return out.dropna(subset=neutral_cols + ["within_target"]).copy(), neutral_cols


def metric_value(summary: pd.DataFrame, model_name: str, mode: str) -> float:
    raw = score_metric(summary, model_name, "raw_asset")
    neutral = score_metric(summary, model_name, "theme_neutral_asset")
    if mode == "raw":
        return raw
    if mode == "neutral":
        return neutral
    if mode == "robust":
        values = [value for value in [raw, neutral] if pd.notna(value)]
        return float(min(values)) if values else float("nan")
    values = [value for value in [raw, neutral] if pd.notna(value)]
    return float(np.mean(values)) if values else float("nan")


def choose_alpha_by_metric(
    train: pd.DataFrame,
    val: pd.DataFrame,
    feature_cols: list[str],
    target_col: str,
    alphas: list[float],
    model_name: str,
    horizon: int,
    protocol: str,
    selection_metric: str,
    args: argparse.Namespace,
) -> tuple[float, float]:
    best_alpha = float(alphas[0])
    best_score = float("-inf")
    for alpha in alphas:
        model = fit_ridge(train, feature_cols, target_col, float(alpha))
        pred = model.predict(val[feature_cols])
        dirs = direction_frame(val, pred, f"{model_name}_val", horizon, protocol)
        rows = evaluation_rows(dirs, args.min_assets, args.min_theme_assets, args.min_themes, args.long_short_fraction)
        summary = summarize_rows(rows)
        score = score_metric(summary, f"{model_name}_val", selection_metric)
        if pd.notna(score) and score > best_score:
            best_alpha = float(alpha)
            best_score = float(score)
    return best_alpha, best_score


def candidate_weights(
    expert_names: list[str],
    mixture_weights: list[float],
    allow_redundant_pairs: bool,
) -> list[dict[str, float]]:
    candidates: list[dict[str, float]] = []
    for name in expert_names:
        candidates.append({name: 1.0})
    for left, right in itertools.combinations(expert_names, 2):
        if not allow_redundant_pairs and {left, right} == {"flat_regression", "theme_from_flat"}:
            continue
        for weight in mixture_weights:
            weight = float(weight)
            if not 0.0 < weight < 1.0:
                continue
            candidates.append({left: weight, right: 1.0 - weight})
    return candidates


def combine_scores(scores: dict[str, np.ndarray], weights: dict[str, float]) -> np.ndarray:
    first = next(iter(scores.values()))
    combined = np.zeros(len(first), dtype=float)
    for expert, weight in weights.items():
        combined = combined + float(weight) * scores[expert]
    return combined


def select_router(
    val_frame: pd.DataFrame,
    val_scores: dict[str, np.ndarray],
    horizon: int,
    protocol: str,
    args: argparse.Namespace,
) -> tuple[dict[str, float], pd.DataFrame]:
    rows: list[dict] = []
    best_weights: dict[str, float] = {EXPERTS[0]: 1.0}
    best_score = float("-inf")
    for idx, weights in enumerate(candidate_weights(EXPERTS, args.mixture_weights, args.allow_redundant_pairs)):
        model_name = f"h{horizon}_{protocol}_p13_candidate_{idx}"
        pred = combine_scores(val_scores, weights)
        dirs = direction_frame(val_frame, pred, model_name, horizon, protocol)
        metric_rows = evaluation_rows(dirs, args.min_assets, args.min_theme_assets, args.min_themes, args.long_short_fraction)
        summary = summarize_rows(metric_rows)
        raw = score_metric(summary, model_name, "raw_asset")
        neutral = score_metric(summary, model_name, "theme_neutral_asset")
        theme = score_metric(summary, model_name, "theme_selection")
        base_score = metric_value(summary, model_name, args.selection_mode)
        period_scores: list[float] = []
        for year, year_frame in val_frame.assign(_pred=pred).groupby(val_frame["date"].dt.year, sort=True):
            year_model = f"{model_name}_year_{int(year)}"
            year_dirs = direction_frame(year_frame, year_frame["_pred"].to_numpy(dtype=float), year_model, horizon, protocol)
            year_rows = evaluation_rows(
                year_dirs,
                args.min_assets,
                args.min_theme_assets,
                args.min_themes,
                args.long_short_fraction,
            )
            year_summary = summarize_rows(year_rows)
            year_score = metric_value(year_summary, year_model, args.selection_mode)
            if pd.notna(year_score):
                period_scores.append(float(year_score))
        stability_score = min([base_score] + period_scores) if pd.notna(base_score) and period_scores else base_score
        router_score = stability_score if args.router_validation_mode == "year_stability" else base_score
        active_count = sum(weight > 0 for weight in weights.values())
        penalized_score = router_score - args.complexity_penalty * max(0, active_count - 1)
        row = {
            "horizon": horizon,
            "protocol": protocol,
            "candidate": model_name,
            "active_count": active_count,
            "raw_rankic": raw,
            "theme_neutral_rankic": neutral,
            "theme_selection_rankic": theme,
            "selection_mode": args.selection_mode,
            "router_validation_mode": args.router_validation_mode,
            "selection_score": base_score,
            "period_min_selection_score": stability_score,
            "penalized_selection_score": penalized_score,
        }
        for expert in EXPERTS:
            row[f"weight_{expert}"] = float(weights.get(expert, 0.0))
        rows.append(row)
        if pd.notna(penalized_score) and penalized_score > best_score:
            best_score = float(penalized_score)
            best_weights = weights
    return best_weights, pd.DataFrame(rows)


def evaluate_horizon(
    frame: pd.DataFrame,
    horizon: int,
    protocol: str,
    feature_cols: list[str],
    args: argparse.Namespace,
) -> tuple[pd.DataFrame, list[dict], pd.DataFrame]:
    train = frame[frame["split"] == "train"].copy()
    val = frame[frame["split"] == "val"].copy()
    train_val = frame[frame["split"].isin(["train", "val"])].copy()
    test = frame[frame["split"] == "test"].copy()
    within_all, within_cols = make_within_frame(frame, feature_cols, args.min_theme_assets)
    within_train = within_all[within_all["split"] == "train"].copy()
    within_val = within_all[within_all["split"] == "val"].copy()
    within_train_val = within_all[within_all["split"].isin(["train", "val"])].copy()
    within_test = within_all[within_all["split"] == "test"].copy()

    configs: list[dict] = []
    directions: list[pd.DataFrame] = []

    flat_alpha, flat_val_score = choose_alpha_by_metric(
        train,
        val,
        feature_cols,
        "asset_train_target",
        args.alphas,
        f"h{horizon}_{protocol}_flat_regression",
        horizon,
        protocol,
        "raw_asset",
        args,
    )
    flat_train = fit_ridge(train, feature_cols, "asset_train_target", flat_alpha)
    flat_final = fit_ridge(train_val, feature_cols, "asset_train_target", flat_alpha)
    configs.append(
        {
            "horizon": horizon,
            "protocol": protocol,
            "model": "flat_regression",
            "regularization": flat_alpha,
            "val_selection_metric": "raw_asset",
            "val_rankic": flat_val_score,
        }
    )

    p12_c, p12_val_score, p12_val_metrics = choose_classifier_c(
        train,
        val,
        feature_cols,
        args.cs,
        "top_minus_bottom",
        horizon,
        protocol,
        args,
    )
    p12_train = fit_classifier(train, feature_cols, p12_c)
    p12_final = fit_classifier(train_val, feature_cols, p12_c)
    configs.append(
        {
            "horizon": horizon,
            "protocol": protocol,
            "model": "p12_top_minus_bottom",
            "regularization": p12_c,
            "val_selection_metric": "raw_asset",
            "val_rankic": p12_val_score,
            "val_cross_entropy": p12_val_metrics.get("cross_entropy", np.nan),
        }
    )

    within_alpha, within_val_score = choose_alpha_by_metric(
        within_train,
        within_val,
        within_cols,
        "within_target",
        args.alphas,
        f"h{horizon}_{protocol}_within_ranker",
        horizon,
        protocol,
        "theme_neutral_asset",
        args,
    )
    within_train_model = fit_ridge(within_train, within_cols, "within_target", within_alpha)
    within_final_model = fit_ridge(within_train_val, within_cols, "within_target", within_alpha)
    configs.append(
        {
            "horizon": horizon,
            "protocol": protocol,
            "model": "within_ranker",
            "regularization": within_alpha,
            "val_selection_metric": "theme_neutral_asset",
            "val_rankic": within_val_score,
        }
    )

    val_flat_raw = flat_train.predict(within_val[feature_cols])
    test_flat_raw = flat_final.predict(within_test[feature_cols])
    val_p12_raw = probability_score(class_probabilities(p12_train, within_val, feature_cols), "top_minus_bottom")
    test_p12_raw = probability_score(class_probabilities(p12_final, within_test, feature_cols), "top_minus_bottom")
    val_theme_raw = theme_mean_zscore(within_val, val_flat_raw)
    test_theme_raw = theme_mean_zscore(within_test, test_flat_raw)
    val_within_raw = within_train_model.predict(within_val[within_cols])
    test_within_raw = within_final_model.predict(within_test[within_cols])

    val_scores = {
        "flat_regression": date_zscore(within_val, val_flat_raw),
        "p12_top_minus_bottom": date_zscore(within_val, val_p12_raw),
        "theme_from_flat": val_theme_raw,
        "within_ranker": date_zscore(within_val, val_within_raw),
    }
    test_scores = {
        "flat_regression": date_zscore(within_test, test_flat_raw),
        "p12_top_minus_bottom": date_zscore(within_test, test_p12_raw),
        "theme_from_flat": test_theme_raw,
        "within_ranker": date_zscore(within_test, test_within_raw),
    }

    for expert in EXPERTS:
        directions.append(
            direction_frame(
                within_test,
                test_scores[expert],
                f"h{horizon}_{protocol}_p13_expert_{expert}",
                horizon,
                protocol,
            )
        )

    best_weights, router_rows = select_router(within_val, val_scores, horizon, protocol, args)
    test_moe = combine_scores(test_scores, best_weights)
    directions.append(
        direction_frame(
            within_test,
            test_moe,
            f"h{horizon}_{protocol}_p13_low_capacity_moe",
            horizon,
            protocol,
        )
    )
    configs.append(
        {
            "horizon": horizon,
            "protocol": protocol,
            "model": "p13_low_capacity_moe",
            "regularization": np.nan,
            "val_selection_metric": args.selection_mode,
            "val_rankic": router_rows["penalized_selection_score"].max(),
            **{f"weight_{expert}": float(best_weights.get(expert, 0.0)) for expert in EXPERTS},
        }
    )
    return pd.concat(directions, ignore_index=True), configs, router_rows


def main() -> None:
    args = parse_args()
    horizons = [int(item) for item in args.horizons]
    raw = pd.read_csv(args.data)
    raw["date"] = pd.to_datetime(raw["date"])
    raw["symbol"] = raw["symbol"].astype(str)
    for column in ["open", "high", "low", "close", "volume"]:
        raw[column] = pd.to_numeric(raw[column], errors="coerce")
    raw = raw.dropna(subset=["open", "high", "low", "close"]).copy()
    manifest = load_manifest(Path(args.manifest))
    raw = filter_universe(raw, manifest, args.universe)
    if raw.empty:
        raise SystemExit(f"No OHLCV rows after universe filter: {args.universe}")

    features = build_financial_features(
        raw,
        horizons=horizons,
        market_symbols=sorted(raw["symbol"].unique()),
        train_end=args.train_end,
        val_end=args.val_end,
    )
    features = attach_theme_buckets(features, manifest)
    features = add_target_end_dates(features, horizons)
    features = add_hierarchical_targets(features, horizons)
    features = add_return_bins(features, horizons, args.top_fraction)

    baseline_cols = [column for column in RETURN_VOL_FEATURES if column in features.columns]
    kline_cols = [column for column in finlite_feature_columns() if column in features.columns]
    feature_cols = sorted(set(baseline_cols + kline_cols))
    if not feature_cols:
        raise SystemExit("No feature columns available.")

    all_directions = []
    all_configs: list[dict] = []
    router_frames = []
    split_rows: list[dict] = []
    for protocol in ["purged_embargo"]:
        for horizon in horizons:
            frame = horizon_frame(features, horizon, feature_cols, protocol, args.train_end, args.val_end)
            frame["target_bin"] = frame[f"return_bin_{horizon}"]
            needed = ["asset_train_target", "target_bin"] + feature_cols
            frame = frame.dropna(subset=needed).copy()
            frame["target_bin"] = frame["target_bin"].astype(int)
            split_rows.append(
                {
                    "universe": args.universe,
                    "horizon": horizon,
                    "protocol": protocol,
                    "train_rows": int((frame["split"] == "train").sum()),
                    "val_rows": int((frame["split"] == "val").sum()),
                    "test_rows": int((frame["split"] == "test").sum()),
                    "test_dates": int(frame.loc[frame["split"] == "test", "date"].nunique()),
                    "assets": int(frame["symbol"].nunique()),
                    "theme_buckets": int(frame["theme_bucket"].nunique()),
                    "feature_count": len(feature_cols),
                }
            )
            if not args.quiet:
                print(f"[P13] universe={args.universe} protocol={protocol} horizon={horizon}", flush=True)
            directions, configs, router_rows = evaluate_horizon(frame, horizon, protocol, feature_cols, args)
            all_directions.append(directions)
            all_configs.extend(configs)
            router_frames.append(router_rows)

    directions_df = pd.concat(all_directions, ignore_index=True)
    rows = evaluation_rows(directions_df, args.min_assets, args.min_theme_assets, args.min_themes, args.long_short_fraction)
    summary = summarize_rows(rows)
    retention = retention_summary(summary)
    configs = pd.DataFrame(all_configs)
    router = pd.concat(router_frames, ignore_index=True)
    split_summary = pd.DataFrame(split_rows)
    focus = retention[
        (retention["protocol"] == "purged_embargo")
        & retention["model"].str.contains("p13_expert|p13_low_capacity_moe", regex=True)
    ].copy()
    focus = focus[
        [
            "protocol",
            "horizon",
            "model",
            "raw_asset",
            "theme_neutral_asset",
            "neutral_retention",
            "theme_selection",
        ]
    ].sort_values(["horizon", "raw_asset"], ascending=[True, False])
    selected_router = (
        configs[configs["model"] == "p13_low_capacity_moe"]
        .copy()
        .sort_values(["horizon", "protocol"])
    )

    metrics_dir = PROJECT_ROOT / "results" / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    prefix = f"{args.output_prefix}_{args.universe}"
    directions_path = metrics_dir / f"{prefix}_directions.csv"
    rows_path = metrics_dir / f"{prefix}_window_rankic.csv"
    summary_path = metrics_dir / f"{prefix}_summary.csv"
    retention_path = metrics_dir / f"{prefix}_retention.csv"
    configs_path = metrics_dir / f"{prefix}_configs.csv"
    router_path = metrics_dir / f"{prefix}_router_sweep.csv"
    split_path = metrics_dir / f"{prefix}_split_summary.csv"
    report_path = metrics_dir / f"{prefix}_report.md"
    directions_df.to_csv(directions_path, index=False)
    rows.to_csv(rows_path, index=False)
    summary.to_csv(summary_path, index=False)
    retention.to_csv(retention_path, index=False)
    configs.to_csv(configs_path, index=False)
    router.to_csv(router_path, index=False)
    split_summary.to_csv(split_path, index=False)

    report_lines = [
        "# P13 Low-Capacity MoE Router",
        "",
        f"data: `{args.data}`",
        f"universe: `{args.universe}`",
        f"horizons: `{', '.join(str(item) for item in horizons)}`",
        f"selection_mode: `{args.selection_mode}`",
        f"router_validation_mode: `{args.router_validation_mode}`",
        f"complexity_penalty: `{args.complexity_penalty}`",
        "",
        "## Idea",
        "",
        "Train four audited experts and select a sparse validation-gated mixture with at most two active experts:",
        "",
        "```text",
        "flat regression / P12 probability / theme-from-flat / within-theme ranker",
        "router score = validation selection score - complexity penalty",
        "```",
        "",
        "## Split Summary",
        "",
        safe_markdown_table(split_summary),
        "",
        "## Purged / Embargo Focus",
        "",
        safe_markdown_table(focus),
        "",
        "## Selected Router",
        "",
        safe_markdown_table(selected_router),
        "",
        "## Selected Configs",
        "",
        safe_markdown_table(configs),
        "",
        "Interpretation: research ranking output only, not investment advice.",
        "",
        f"Saved directions: `{directions_path}`",
        f"Saved window RankIC: `{rows_path}`",
        f"Saved summary: `{summary_path}`",
        f"Saved retention: `{retention_path}`",
        f"Saved configs: `{configs_path}`",
        f"Saved router sweep: `{router_path}`",
    ]
    report_path.write_text("\n".join(report_lines) + "\n", encoding="utf-8")
    print(safe_markdown_table(focus))
    print(f"\nSaved report: {report_path}")


if __name__ == "__main__":
    main()
