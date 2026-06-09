from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(PROJECT_ROOT / ".cache" / "matplotlib"))

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, log_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))
SCRIPT_ROOT = PROJECT_ROOT / "scripts"
if str(SCRIPT_ROOT) not in sys.path:
    sys.path.insert(0, str(SCRIPT_ROOT))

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
)
from train_regime_gated_residual_adapter import filter_universe
from tsfm_finance.data.features import build_financial_features, finlite_feature_columns


CLASS_LABELS = [0, 1, 2]
CLASS_NAMES = {0: "bottom", 1: "middle", 2: "top"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="P12 return-bin classification: Chronos-style quantization + cross-entropy for relative return ranking."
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
    parser.add_argument("--min-assets", type=int, default=8)
    parser.add_argument("--min-theme-assets", type=int, default=2)
    parser.add_argument("--min-themes", type=int, default=4)
    parser.add_argument("--long-short-fraction", type=float, default=0.2)
    parser.add_argument("--output-prefix", default="p12_return_bin_classification")
    parser.add_argument("--quiet", action="store_true")
    return parser.parse_args()


def add_return_bins(features: pd.DataFrame, horizons: list[int], top_fraction: float) -> pd.DataFrame:
    if not 0 < top_fraction < 0.5:
        raise ValueError("--top-fraction must be between 0 and 0.5")
    out = features.copy()
    for horizon in horizons:
        target_col = f"target_return_{horizon}"
        rank_pct = out.groupby("date")[target_col].rank(pct=True, method="average")
        out[f"return_bin_{horizon}"] = np.select(
            [rank_pct <= top_fraction, rank_pct >= 1.0 - top_fraction],
            [0, 2],
            default=1,
        )
        out.loc[rank_pct.isna(), f"return_bin_{horizon}"] = np.nan
    return out


def fit_classifier(frame: pd.DataFrame, feature_cols: list[str], c_value: float):
    model = make_pipeline(
        StandardScaler(),
        LogisticRegression(
            C=float(c_value),
            class_weight="balanced",
            max_iter=1000,
            solver="lbfgs",
        ),
    )
    model.fit(frame[feature_cols], frame["target_bin"].astype(int))
    return model


def class_probabilities(model, frame: pd.DataFrame, feature_cols: list[str]) -> pd.DataFrame:
    raw = model.predict_proba(frame[feature_cols])
    classes = list(model.classes_)
    out = pd.DataFrame(0.0, index=frame.index, columns=[f"p_{CLASS_NAMES[label]}" for label in CLASS_LABELS])
    for idx, label in enumerate(classes):
        out[f"p_{CLASS_NAMES[int(label)]}"] = raw[:, idx]
    return out


def probability_score(probs: pd.DataFrame, mode: str) -> np.ndarray:
    score = probs["p_top"].to_numpy(dtype=float) - probs["p_bottom"].to_numpy(dtype=float)
    if mode == "top_minus_bottom":
        return score
    if mode == "confidence_weighted":
        values = probs[["p_bottom", "p_middle", "p_top"]].clip(lower=1e-12).to_numpy(dtype=float)
        entropy = -(values * np.log(values)).sum(axis=1) / np.log(values.shape[1])
        confidence = 1.0 - entropy
        return score * confidence
    raise ValueError(f"unknown probability score mode: {mode}")


def classifier_metrics(model, frame: pd.DataFrame, feature_cols: list[str]) -> dict[str, float]:
    y_true = frame["target_bin"].astype(int).to_numpy()
    probs = class_probabilities(model, frame, feature_cols)
    pred_label = probs[["p_bottom", "p_middle", "p_top"]].to_numpy(dtype=float).argmax(axis=1)
    top_true = (y_true == 2).astype(float)
    top_prob = probs["p_top"].to_numpy(dtype=float)
    return {
        "cross_entropy": float(log_loss(y_true, probs[["p_bottom", "p_middle", "p_top"]], labels=CLASS_LABELS)),
        "class_accuracy": float(accuracy_score(y_true, pred_label)),
        "top_brier": float(np.mean((top_prob - top_true) ** 2)),
        "mean_p_top": float(np.mean(top_prob)),
    }


def choose_ridge_alpha(
    train: pd.DataFrame,
    val: pd.DataFrame,
    feature_cols: list[str],
    alphas: list[float],
    horizon: int,
    protocol: str,
    args: argparse.Namespace,
) -> tuple[float, float]:
    best_alpha = float(alphas[0])
    best_score = float("-inf")
    for alpha in alphas:
        model = fit_ridge(train, feature_cols, "asset_train_target", float(alpha))
        pred = model.predict(val[feature_cols])
        name = f"h{horizon}_{protocol}_flat_kline_regression_val"
        dirs = direction_frame(val, pred, name, horizon, protocol)
        rows = evaluation_rows(dirs, args.min_assets, args.min_theme_assets, args.min_themes, args.long_short_fraction)
        summary = summarize_rows(rows)
        score = score_metric(summary, name, "raw_asset")
        if pd.notna(score) and score > best_score:
            best_alpha = float(alpha)
            best_score = float(score)
    return best_alpha, best_score


def choose_classifier_c(
    train: pd.DataFrame,
    val: pd.DataFrame,
    feature_cols: list[str],
    c_values: list[float],
    mode: str,
    horizon: int,
    protocol: str,
    args: argparse.Namespace,
) -> tuple[float, float, dict[str, float]]:
    best_c = float(c_values[0])
    best_score = float("-inf")
    best_metrics: dict[str, float] = {}
    for c_value in c_values:
        model = fit_classifier(train, feature_cols, float(c_value))
        probs = class_probabilities(model, val, feature_cols)
        pred = probability_score(probs, mode)
        name = f"h{horizon}_{protocol}_p12_{mode}_val"
        dirs = direction_frame(val, pred, name, horizon, protocol)
        rows = evaluation_rows(dirs, args.min_assets, args.min_theme_assets, args.min_themes, args.long_short_fraction)
        summary = summarize_rows(rows)
        score = score_metric(summary, name, "raw_asset")
        if pd.notna(score) and score > best_score:
            best_c = float(c_value)
            best_score = float(score)
            best_metrics = classifier_metrics(model, val, feature_cols)
    return best_c, best_score, best_metrics


def evaluate_horizon(
    frame: pd.DataFrame,
    horizon: int,
    protocol: str,
    feature_cols: list[str],
    args: argparse.Namespace,
) -> tuple[pd.DataFrame, list[dict], list[dict]]:
    train = frame[frame["split"] == "train"].copy()
    val = frame[frame["split"] == "val"].copy()
    train_val = frame[frame["split"].isin(["train", "val"])].copy()
    test = frame[frame["split"] == "test"].copy()
    directions = []
    configs: list[dict] = []
    classifier_rows: list[dict] = []

    ridge_alpha, ridge_val_score = choose_ridge_alpha(train, val, feature_cols, args.alphas, horizon, protocol, args)
    ridge_model = fit_ridge(train_val, feature_cols, "asset_train_target", ridge_alpha)
    ridge_name = f"h{horizon}_{protocol}_flat_kline_regression"
    directions.append(direction_frame(test, ridge_model.predict(test[feature_cols]), ridge_name, horizon, protocol))
    configs.append(
        {
            "horizon": horizon,
            "protocol": protocol,
            "model": ridge_name,
            "model_family": "ridge_regression",
            "regularization": ridge_alpha,
            "val_rankic": ridge_val_score,
            "val_cross_entropy": np.nan,
            "feature_count": len(feature_cols),
        }
    )

    for mode in ["top_minus_bottom", "confidence_weighted"]:
        best_c, val_score, val_metrics = choose_classifier_c(train, val, feature_cols, args.cs, mode, horizon, protocol, args)
        classifier = fit_classifier(train_val, feature_cols, best_c)
        probs = class_probabilities(classifier, test, feature_cols)
        pred = probability_score(probs, mode)
        model_name = f"h{horizon}_{protocol}_p12_{mode}"
        directions.append(direction_frame(test, pred, model_name, horizon, protocol))
        test_metrics = classifier_metrics(classifier, test, feature_cols)
        configs.append(
            {
                "horizon": horizon,
                "protocol": protocol,
                "model": model_name,
                "model_family": "multinomial_logistic_cross_entropy",
                "regularization": best_c,
                "val_rankic": val_score,
                "val_cross_entropy": val_metrics.get("cross_entropy", np.nan),
                "feature_count": len(feature_cols),
            }
        )
        classifier_rows.append(
            {
                "horizon": horizon,
                "protocol": protocol,
                "model": model_name,
                "regularization": best_c,
                **{f"val_{key}": value for key, value in val_metrics.items()},
                **{f"test_{key}": value for key, value in test_metrics.items()},
            }
        )
    return pd.concat(directions, ignore_index=True), configs, classifier_rows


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

    all_directions = []
    all_configs: list[dict] = []
    all_classifier_rows: list[dict] = []
    split_rows: list[dict] = []
    for protocol in ["purged_embargo"]:
        for horizon in horizons:
            frame = horizon_frame(features, horizon, feature_cols, protocol, args.train_end, args.val_end)
            frame["target_bin"] = frame[f"return_bin_{horizon}"]
            needed = ["asset_train_target", "target_bin"] + feature_cols
            frame = frame.dropna(subset=needed).copy()
            frame["target_bin"] = frame["target_bin"].astype(int)
            class_counts = frame.groupby("split")["target_bin"].nunique()
            if class_counts.reindex(["train", "val", "test"]).min() < len(CLASS_LABELS):
                raise SystemExit(f"Not all splits contain all return bins for horizon={horizon}: {class_counts.to_dict()}")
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
                    "feature_count": len(feature_cols),
                    "top_fraction": float(args.top_fraction),
                }
            )
            if not args.quiet:
                print(f"[P12] universe={args.universe} protocol={protocol} horizon={horizon}", flush=True)
            directions, configs, classifier_rows = evaluate_horizon(frame, horizon, protocol, feature_cols, args)
            all_directions.append(directions)
            all_configs.extend(configs)
            all_classifier_rows.extend(classifier_rows)

    directions_df = pd.concat(all_directions, ignore_index=True)
    rows = evaluation_rows(directions_df, args.min_assets, args.min_theme_assets, args.min_themes, args.long_short_fraction)
    summary = summarize_rows(rows)
    retention = retention_summary(summary)
    configs = pd.DataFrame(all_configs)
    classifier_metrics_df = pd.DataFrame(all_classifier_rows)
    split_summary = pd.DataFrame(split_rows)
    focus = retention[
        (retention["protocol"] == "purged_embargo")
        & retention["model"].str.contains("flat_kline_regression|p12_", regex=True)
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

    metrics_dir = PROJECT_ROOT / "results" / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    prefix = f"{args.output_prefix}_{args.universe}"
    directions_path = metrics_dir / f"{prefix}_directions.csv"
    rows_path = metrics_dir / f"{prefix}_window_rankic.csv"
    summary_path = metrics_dir / f"{prefix}_summary.csv"
    retention_path = metrics_dir / f"{prefix}_retention.csv"
    configs_path = metrics_dir / f"{prefix}_configs.csv"
    classifier_path = metrics_dir / f"{prefix}_classifier_metrics.csv"
    split_path = metrics_dir / f"{prefix}_split_summary.csv"
    report_path = metrics_dir / f"{prefix}_report.md"
    directions_df.to_csv(directions_path, index=False)
    rows.to_csv(rows_path, index=False)
    summary.to_csv(summary_path, index=False)
    retention.to_csv(retention_path, index=False)
    configs.to_csv(configs_path, index=False)
    classifier_metrics_df.to_csv(classifier_path, index=False)
    split_summary.to_csv(split_path, index=False)

    report_lines = [
        "# P12 Return-Bin Classification",
        "",
        f"data: `{args.data}`",
        f"universe: `{args.universe}`",
        f"horizons: `{', '.join(str(item) for item in horizons)}`",
        f"top_fraction: `{args.top_fraction}`",
        "",
        "## Idea",
        "",
        "Discretize future cross-sectional returns into bottom/middle/top bins and train multinomial logistic models with cross-entropy.",
        "",
        "```text",
        "score = P(top future return bin) - P(bottom future return bin)",
        "confidence_score = score * (1 - normalized entropy)",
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
        "## Selected Configs",
        "",
        safe_markdown_table(configs),
        "",
        "## Classification Metrics",
        "",
        safe_markdown_table(classifier_metrics_df),
        "",
        "Interpretation: research ranking output only, not investment advice.",
        "",
        f"Saved directions: `{directions_path}`",
        f"Saved window RankIC: `{rows_path}`",
        f"Saved summary: `{summary_path}`",
        f"Saved retention: `{retention_path}`",
        f"Saved configs: `{configs_path}`",
        f"Saved classifier metrics: `{classifier_path}`",
    ]
    report_path.write_text("\n".join(report_lines) + "\n", encoding="utf-8")
    print(safe_markdown_table(focus))
    print(f"\nSaved report: {report_path}")


if __name__ == "__main__":
    main()
