from __future__ import annotations

import argparse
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

from train_mid_horizon_residual_adaptation import RETURN_VOL_FEATURES, load_manifest, safe_markdown_table
from train_p9_hierarchical_theme_adapter import (
    add_hierarchical_targets,
    add_target_end_dates,
    attach_theme_buckets,
    direction_frame,
    evaluation_rows,
    fit_ridge,
    horizon_frame,
    neutral_asset_frame,
    retention_summary,
    score_metric,
    summarize_rows,
)
from train_regime_gated_residual_adapter import filter_universe
from tsfm_finance.data.features import build_financial_features, finlite_feature_columns


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="P10 layered feature importance for guarded P9 outputs.")
    parser.add_argument(
        "--data",
        default=str(PROJECT_ROOT / "data" / "processed" / "yfinance_personal_watchlist_daily_ohlcv_latest.csv"),
    )
    parser.add_argument("--manifest", default=str(PROJECT_ROOT / "configs" / "stock_universes.csv"))
    parser.add_argument("--universe", default="personal_watchlist_etf")
    parser.add_argument("--horizon", type=int, default=20)
    parser.add_argument("--train-end", default="2021-12-31")
    parser.add_argument("--val-end", default="2023-12-31")
    parser.add_argument("--alphas", type=float, nargs="+", default=[0.01, 0.1, 1.0, 10.0, 100.0, 1000.0])
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--min-assets", type=int, default=8)
    parser.add_argument("--min-theme-assets", type=int, default=2)
    parser.add_argument("--min-themes", type=int, default=4)
    parser.add_argument("--long-short-fraction", type=float, default=0.2)
    parser.add_argument(
        "--output-prefix",
        default=str(PROJECT_ROOT / "results" / "metrics" / "p10_layered_importance"),
    )
    return parser.parse_args()


def group_map(feature_cols: list[str], prefix: str = "") -> dict[str, list[str]]:
    def col(name: str) -> str:
        return f"{prefix}{name}"

    raw_groups = {
        "asset_return_vol": [
            "log_return",
            "return_mean_5",
            "return_std_5",
            "realized_vol_5",
            "return_mean_10",
            "return_std_10",
            "realized_vol_10",
            "return_mean_20",
            "return_std_20",
            "realized_vol_20",
            "excess_return",
            "regional_excess_return",
            "theme_excess_return",
        ],
        "market_theme_context": [
            "market_return",
            "market_return_mean_20",
            "market_realized_vol_20",
            "regional_market_return",
            "regional_market_return_mean_20",
            "regional_market_realized_vol_20",
            "theme_market_return",
            "theme_market_return_mean_20",
            "theme_market_realized_vol_20",
        ],
        "kline_shape": [
            "log_open_to_prev_close",
            "log_high_to_prev_close",
            "log_low_to_prev_close",
            "candle_body",
            "candle_range",
            "upper_shadow",
            "lower_shadow",
            "kline_close_location",
            "kline_body_to_range",
            "kline_upper_shadow_to_range",
            "kline_lower_shadow_to_range",
            "kline_shadow_balance",
            "kline_true_range_pct",
        ],
        "kline_shock_regime": [
            "kline_gap_abs",
            "kline_return_abs",
            "kline_body_direction",
            "kline_return_direction",
            "kline_gap_direction",
            "kline_reversal_pressure",
            "kline_range_z_20",
            "kline_body_z_20",
            "kline_return_z_20",
            "kline_atr_14",
            "kline_atr_z_60",
            "kline_volatility_regime_60",
            "kline_range_shock_regime",
            "kline_gap_shock_regime",
        ],
        "volume_trend_interaction": [
            "volume_z_20",
            "kline_trend_strength_20",
            "kline_trend_regime_20",
            "kline_volume_shock_regime",
            "kline_price_volume_interaction",
            "kline_abs_return_volume_interaction",
            "kline_trend_volume_alignment",
        ],
        "identity_theme_flags": [
            "is_us_equity",
            "is_china_equity",
            "is_crypto",
            "is_china_ai_tech",
            "is_china_broad",
            "is_us_large_cap",
        ],
    }
    available = set(feature_cols)
    groups = {
        name: [col(item) for item in cols if col(item) in available]
        for name, cols in raw_groups.items()
    }
    covered = {item for cols in groups.values() for item in cols}
    groups["other"] = [item for item in feature_cols if item not in covered]
    return {name: cols for name, cols in groups.items() if cols}


def select_alpha(
    train: pd.DataFrame,
    val: pd.DataFrame,
    feature_cols: list[str],
    target_col: str,
    alphas: list[float],
    horizon: int,
    protocol: str,
    model_name: str,
    selection_metric: str,
    args: argparse.Namespace,
) -> tuple[float, float]:
    best_alpha = alphas[0]
    best_score = float("-inf")
    for alpha in alphas:
        model = fit_ridge(train, feature_cols, target_col, alpha)
        pred = model.predict(val[feature_cols])
        dirs = direction_frame(val, pred, f"{model_name}_val", horizon, protocol)
        rows = evaluation_rows(dirs, args.min_assets, args.min_theme_assets, args.min_themes, args.long_short_fraction)
        summary = summarize_rows(rows)
        score = score_metric(summary, f"{model_name}_val", selection_metric)
        if pd.notna(score) and score > best_score:
            best_alpha = float(alpha)
            best_score = float(score)
    return best_alpha, best_score


def model_scores(
    frame: pd.DataFrame,
    pred: np.ndarray,
    model_name: str,
    horizon: int,
    protocol: str,
    args: argparse.Namespace,
) -> dict[str, float]:
    dirs = direction_frame(frame, pred, model_name, horizon, protocol)
    rows = evaluation_rows(dirs, args.min_assets, args.min_theme_assets, args.min_themes, args.long_short_fraction)
    summary = summarize_rows(rows)
    retention = retention_summary(summary)
    if retention.empty:
        return {"raw_asset": np.nan, "theme_neutral_asset": np.nan, "theme_selection": np.nan}
    row = retention[retention["model"] == model_name]
    if row.empty:
        row = retention.iloc[[0]]
    return {
        "raw_asset": float(row.iloc[0].get("raw_asset", np.nan)),
        "theme_neutral_asset": float(row.iloc[0].get("theme_neutral_asset", np.nan)),
        "theme_selection": float(row.iloc[0].get("theme_selection", np.nan)),
    }


def permute_within_date(frame: pd.DataFrame, columns: list[str], seed: int) -> pd.DataFrame:
    out = frame.copy()
    rng = np.random.default_rng(seed)
    for _, index in out.groupby("date", sort=False).groups.items():
        idx = np.asarray(list(index))
        if len(idx) < 2:
            continue
        permuted_idx = rng.permutation(idx)
        out.loc[idx, columns] = out.loc[permuted_idx, columns].to_numpy()
    return out


def permutation_importance(
    model,
    test: pd.DataFrame,
    feature_cols: list[str],
    groups: dict[str, list[str]],
    base_scores: dict[str, float],
    model_name: str,
    horizon: int,
    protocol: str,
    args: argparse.Namespace,
) -> pd.DataFrame:
    rows = []
    for group_name, cols in groups.items():
        if not cols:
            continue
        repeat_scores = []
        for repeat in range(args.repeats):
            perturbed = permute_within_date(test, cols, args.seed + repeat * 997 + len(group_name))
            pred = model.predict(perturbed[feature_cols])
            scores = model_scores(perturbed, pred, f"{model_name}_perm_{group_name}_{repeat}", horizon, protocol, args)
            repeat_scores.append(scores)
        for metric in ["raw_asset", "theme_neutral_asset", "theme_selection"]:
            values = np.asarray([item[metric] for item in repeat_scores], dtype=float)
            rows.append(
                {
                    "model": model_name,
                    "group": group_name,
                    "feature_count": len(cols),
                    "metric": metric,
                    "base_rankic": base_scores.get(metric, np.nan),
                    "permuted_rankic_mean": float(np.nanmean(values)),
                    "permuted_rankic_std": float(np.nanstd(values, ddof=1)) if len(values) > 1 else 0.0,
                    "rankic_drop": float(base_scores.get(metric, np.nan) - np.nanmean(values)),
                }
            )
    return pd.DataFrame(rows).sort_values(["model", "metric", "rankic_drop"], ascending=[True, True, False])


def coefficient_contribution(model, feature_cols: list[str], groups: dict[str, list[str]], model_name: str) -> pd.DataFrame:
    ridge = model.named_steps["ridge"]
    coefs = pd.Series(ridge.coef_, index=feature_cols, dtype=float)
    total_abs = float(coefs.abs().sum())
    rows = []
    for group_name, cols in groups.items():
        abs_sum = float(coefs[cols].abs().sum())
        rows.append(
            {
                "model": model_name,
                "group": group_name,
                "feature_count": len(cols),
                "coef_abs_sum": abs_sum,
                "coef_abs_share": abs_sum / total_abs if total_abs > 0 else np.nan,
                "coef_signed_sum": float(coefs[cols].sum()),
            }
        )
    return pd.DataFrame(rows).sort_values(["model", "coef_abs_share"], ascending=[True, False])


def per_date_explanation(
    model,
    test: pd.DataFrame,
    feature_cols: list[str],
    groups: dict[str, list[str]],
    model_name: str,
    names: pd.DataFrame,
    limit: int = 8,
) -> pd.DataFrame:
    latest_date = test["date"].max()
    latest = test[test["date"] == latest_date].copy()
    pred = model.predict(latest[feature_cols])
    latest["pred_score"] = pred
    latest["rank"] = latest["pred_score"].rank(ascending=False, method="min").astype(int)
    latest = latest.sort_values("rank").head(limit).copy().reset_index(drop=True)
    scaler = model.named_steps["standardscaler"]
    ridge = model.named_steps["ridge"]
    z = pd.DataFrame(scaler.transform(latest[feature_cols]), columns=feature_cols, index=latest.index)
    contribution = z.mul(ridge.coef_, axis=1)
    meta = names[["symbol", "name", "theme"]].drop_duplicates("symbol")
    latest = latest.merge(meta, on="symbol", how="left")
    rows = []
    for idx, row in latest.iterrows():
        item = {
            "model": model_name,
            "origin_date": pd.Timestamp(row["date"]).date().isoformat(),
            "rank": int(row["rank"]),
            "symbol": row["symbol"],
            "name": row.get("name", row["symbol"]),
            "theme_bucket": row["theme_bucket"],
            "pred_score": float(row["pred_score"]),
            "true_return": float(row["target"]),
        }
        for group_name, cols in groups.items():
            item[f"contrib_{group_name}"] = float(contribution.loc[idx, cols].sum())
        rows.append(item)
    return pd.DataFrame(rows)


def main() -> None:
    args = parse_args()
    horizon = int(args.horizon)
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
        horizons=[horizon],
        market_symbols=sorted(raw["symbol"].unique()),
        train_end=args.train_end,
        val_end=args.val_end,
    )
    features = attach_theme_buckets(features, manifest)
    features = add_target_end_dates(features, [horizon])
    features = add_hierarchical_targets(features, [horizon])
    baseline_cols = [column for column in RETURN_VOL_FEATURES if column in features.columns]
    kline_cols = [column for column in finlite_feature_columns() if column in features.columns]
    feature_cols = sorted(set(baseline_cols + kline_cols))
    frame = horizon_frame(features, horizon, feature_cols, "purged_embargo", args.train_end, args.val_end)
    train = frame[frame["split"] == "train"].copy()
    val = frame[frame["split"] == "val"].copy()
    train_val = frame[frame["split"].isin(["train", "val"])].copy()
    test = frame[frame["split"] == "test"].copy()

    flat_alpha, flat_val_score = select_alpha(
        train,
        val,
        feature_cols,
        "asset_train_target",
        args.alphas,
        horizon,
        "purged_embargo",
        "p10_flat_final",
        "raw_asset",
        args,
    )
    flat_model = fit_ridge(train_val, feature_cols, "asset_train_target", flat_alpha)
    flat_pred = flat_model.predict(test[feature_cols])
    flat_scores = model_scores(test, flat_pred, "p10_flat_final", horizon, "purged_embargo", args)
    flat_groups = group_map(feature_cols)

    within_all, within_cols = neutral_asset_frame(frame, feature_cols, args.min_theme_assets)
    within_train = within_all[within_all["split"] == "train"].copy()
    within_val = within_all[within_all["split"] == "val"].copy()
    within_train_val = within_all[within_all["split"].isin(["train", "val"])].copy()
    within_test = within_all[within_all["split"] == "test"].copy()
    within_alpha, within_val_score = select_alpha(
        within_train,
        within_val,
        within_cols,
        "within_target",
        args.alphas,
        horizon,
        "purged_embargo",
        "p10_within_neutral",
        "theme_neutral_asset",
        args,
    )
    within_model = fit_ridge(within_train_val, within_cols, "within_target", within_alpha)
    within_pred = within_model.predict(within_test[within_cols])
    within_scores = model_scores(within_test, within_pred, "p10_within_neutral", horizon, "purged_embargo", args)
    within_groups = group_map(within_cols, prefix="within__")

    importance = pd.concat(
        [
            permutation_importance(
                flat_model,
                test,
                feature_cols,
                flat_groups,
                flat_scores,
                "p10_flat_final",
                horizon,
                "purged_embargo",
                args,
            ),
            permutation_importance(
                within_model,
                within_test,
                within_cols,
                within_groups,
                within_scores,
                "p10_within_neutral",
                horizon,
                "purged_embargo",
                args,
            ),
        ],
        ignore_index=True,
    )
    coefficients = pd.concat(
        [
            coefficient_contribution(flat_model, feature_cols, flat_groups, "p10_flat_final"),
            coefficient_contribution(within_model, within_cols, within_groups, "p10_within_neutral"),
        ],
        ignore_index=True,
    )
    explanations = pd.concat(
        [
            per_date_explanation(flat_model, test, feature_cols, flat_groups, "p10_flat_final", manifest),
            per_date_explanation(within_model, within_test, within_cols, within_groups, "p10_within_neutral", manifest),
        ],
        ignore_index=True,
    )
    model_summary = pd.DataFrame(
        [
            {
                "model": "p10_flat_final",
                "alpha": flat_alpha,
                "val_rankic": flat_val_score,
                **flat_scores,
            },
            {
                "model": "p10_within_neutral",
                "alpha": within_alpha,
                "val_rankic": within_val_score,
                **within_scores,
            },
        ]
    )

    prefix = Path(args.output_prefix)
    prefix.parent.mkdir(parents=True, exist_ok=True)
    summary_path = prefix.with_name(prefix.name + "_summary.csv")
    importance_path = prefix.with_name(prefix.name + "_permutation.csv")
    coefficients_path = prefix.with_name(prefix.name + "_coefficients.csv")
    explanations_path = prefix.with_name(prefix.name + "_latest_explanations.csv")
    report_path = prefix.with_name(prefix.name + "_report.md")
    model_summary.to_csv(summary_path, index=False)
    importance.to_csv(importance_path, index=False)
    coefficients.to_csv(coefficients_path, index=False)
    explanations.to_csv(explanations_path, index=False)

    focus_importance = importance[
        ((importance["model"] == "p10_flat_final") & (importance["metric"] == "raw_asset"))
        | ((importance["model"] == "p10_within_neutral") & (importance["metric"] == "theme_neutral_asset"))
    ].sort_values(["model", "rankic_drop"], ascending=[True, False])
    report_lines = [
        "# P10 Layered Importance Attribution",
        "",
        f"universe: `{args.universe}`",
        f"horizon: `{horizon}`",
        "protocol: `purged_embargo`",
        f"permutation repeats: `{args.repeats}`",
        "",
        "## Model Summary",
        "",
        safe_markdown_table(model_summary),
        "",
        "## Main Permutation Importance",
        "",
        safe_markdown_table(focus_importance),
        "",
        "## Ridge Group Contribution",
        "",
        safe_markdown_table(coefficients),
        "",
        "## Latest Top-Asset Explanation",
        "",
        safe_markdown_table(explanations),
        "",
        "Interpretation: positive RankIC drop means the group was useful; negative drop means the model may be overusing noisy information from that group.",
        "",
        f"Saved summary: `{summary_path}`",
        f"Saved permutation importance: `{importance_path}`",
        f"Saved coefficients: `{coefficients_path}`",
        f"Saved explanations: `{explanations_path}`",
    ]
    report_path.write_text("\n".join(report_lines) + "\n", encoding="utf-8")
    print(safe_markdown_table(model_summary))
    print()
    print(safe_markdown_table(focus_importance))
    print(f"\nSaved report: {report_path}")


if __name__ == "__main__":
    main()
