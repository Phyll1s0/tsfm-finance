from __future__ import annotations

import argparse
import os
import sys
import warnings
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(PROJECT_ROOT / ".cache" / "matplotlib"))

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", category=pd.errors.PerformanceWarning)

SRC_ROOT = PROJECT_ROOT / "src"
SCRIPT_ROOT = PROJECT_ROOT / "scripts"
for path in [SRC_ROOT, SCRIPT_ROOT]:
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "P17 K-line token transition language: a lightweight Kronos-style "
            "discrete-state branch for ETF ranking."
        )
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
    parser.add_argument("--token-windows", type=int, nargs="+", default=[5, 10, 20, 40, 60])
    parser.add_argument("--min-assets", type=int, default=8)
    parser.add_argument("--min-theme-assets", type=int, default=2)
    parser.add_argument("--min-themes", type=int, default=4)
    parser.add_argument("--long-short-fraction", type=float, default=0.2)
    parser.add_argument("--output-prefix", default="p17_kline_token_language")
    parser.add_argument("--quiet", action="store_true")
    return parser.parse_args()


def safe_divide(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
    result = numerator / denominator.replace(0, np.nan)
    return result.replace([np.inf, -np.inf], np.nan)


def _bin_ternary(values: pd.Series, low: float, high: float) -> pd.Series:
    return pd.Series(
        np.select([values < low, values > high], [-1.0, 1.0], default=0.0),
        index=values.index,
        dtype=float,
    ).where(values.notna())


def _rolling_entropy(tokens: pd.Series, window: int) -> pd.Series:
    def entropy(values: np.ndarray) -> float:
        values = values[~np.isnan(values)]
        if len(values) == 0:
            return np.nan
        _, counts = np.unique(values.astype(int), return_counts=True)
        probs = counts / counts.sum()
        raw = -float(np.sum(probs * np.log(probs)))
        return raw / np.log(len(probs)) if len(probs) > 1 else 0.0

    return tokens.rolling(window, min_periods=window).apply(entropy, raw=True)


def _rolling_current_share(tokens: pd.Series, window: int) -> pd.Series:
    def share(values: np.ndarray) -> float:
        values = values[~np.isnan(values)]
        if len(values) == 0:
            return np.nan
        return float(np.mean(values == values[-1]))

    return tokens.rolling(window, min_periods=window).apply(share, raw=True)


def add_kline_token_language_features(features: pd.DataFrame, windows: list[int]) -> tuple[pd.DataFrame, list[str]]:
    out = features.sort_values(["symbol", "date"]).copy()
    pieces = []
    for _, frame in out.groupby("symbol", sort=False):
        data = frame.sort_values("date").copy()
        token = pd.DataFrame(index=data.index)
        direction = np.sign(pd.to_numeric(data["log_return"], errors="coerce")).replace(0, np.nan).fillna(0.0)
        body_direction = np.sign(pd.to_numeric(data["candle_body"], errors="coerce")).replace(0, np.nan).fillna(0.0)
        location = _bin_ternary(pd.to_numeric(data["kline_close_location"], errors="coerce"), -0.25, 0.25).fillna(0.0)
        trend = pd.to_numeric(data["kline_trend_regime_20"], errors="coerce").fillna(0.0)
        volatility = pd.to_numeric(data["kline_volatility_regime_60"], errors="coerce").fillna(0.0)
        range_shock = pd.to_numeric(data["kline_range_shock_regime"], errors="coerce").fillna(0.0)
        volume_shock = pd.to_numeric(data["kline_volume_shock_regime"], errors="coerce").fillna(0.0)
        gap_shock = pd.to_numeric(data["kline_gap_shock_regime"], errors="coerce").fillna(0.0)
        shock_level = pd.concat([range_shock, volume_shock, gap_shock], axis=1).max(axis=1).clip(0, 2)

        # Compact mixed-radix code. This is intentionally interpretable instead of learned at scale.
        token_id = (
            (direction + 1)
            + 3 * (body_direction + 1)
            + 9 * (location + 1)
            + 27 * (trend + 1)
            + 81 * (volatility + 1)
            + 243 * shock_level
        ).astype(float)
        direction_flip = direction.ne(direction.shift(1)).astype(float)
        token_change = token_id.ne(token_id.shift(1)).astype(float)
        reversal_up = ((direction.shift(1) < 0) & (direction > 0)).astype(float)
        reversal_down = ((direction.shift(1) > 0) & (direction < 0)).astype(float)
        shock_after_up = ((direction.shift(1) > 0) & (shock_level > 0)).astype(float)
        shock_after_down = ((direction.shift(1) < 0) & (shock_level > 0)).astype(float)
        trend_alignment = direction * trend
        body_location_agreement = (body_direction * location > 0).astype(float)

        token["p17_token_id"] = token_id
        for window in windows:
            token[f"p17_token_entropy_{window}"] = _rolling_entropy(token_id, window)
            token[f"p17_current_token_share_{window}"] = _rolling_current_share(token_id, window)
            token[f"p17_token_change_rate_{window}"] = token_change.rolling(window, min_periods=window).mean()
            token[f"p17_direction_flip_rate_{window}"] = direction_flip.rolling(window, min_periods=window).mean()
            token[f"p17_up_share_{window}"] = (direction > 0).astype(float).rolling(window, min_periods=window).mean()
            token[f"p17_down_share_{window}"] = (direction < 0).astype(float).rolling(window, min_periods=window).mean()
            token[f"p17_body_up_share_{window}"] = (body_direction > 0).astype(float).rolling(window, min_periods=window).mean()
            token[f"p17_close_high_share_{window}"] = (location > 0).astype(float).rolling(window, min_periods=window).mean()
            token[f"p17_close_low_share_{window}"] = (location < 0).astype(float).rolling(window, min_periods=window).mean()
            token[f"p17_trend_up_share_{window}"] = (trend > 0).astype(float).rolling(window, min_periods=window).mean()
            token[f"p17_trend_down_share_{window}"] = (trend < 0).astype(float).rolling(window, min_periods=window).mean()
            token[f"p17_high_vol_share_{window}"] = (volatility > 0).astype(float).rolling(window, min_periods=window).mean()
            token[f"p17_low_vol_share_{window}"] = (volatility < 0).astype(float).rolling(window, min_periods=window).mean()
            token[f"p17_shock_share_{window}"] = (shock_level > 0).astype(float).rolling(window, min_periods=window).mean()
            token[f"p17_extreme_shock_share_{window}"] = (shock_level >= 2).astype(float).rolling(window, min_periods=window).mean()
            token[f"p17_reversal_up_rate_{window}"] = reversal_up.rolling(window, min_periods=window).mean()
            token[f"p17_reversal_down_rate_{window}"] = reversal_down.rolling(window, min_periods=window).mean()
            token[f"p17_shock_after_up_rate_{window}"] = shock_after_up.rolling(window, min_periods=window).mean()
            token[f"p17_shock_after_down_rate_{window}"] = shock_after_down.rolling(window, min_periods=window).mean()
            token[f"p17_trend_alignment_mean_{window}"] = trend_alignment.rolling(window, min_periods=window).mean()
            token[f"p17_body_location_agreement_{window}"] = (
                body_location_agreement.rolling(window, min_periods=window).mean()
            )
        pieces.append(token)
    token_features = pd.concat(pieces).sort_index()
    added = [column for column in token_features.columns if column != "p17_token_id"]
    out = pd.concat([out, token_features], axis=1)
    return out, added


def select_alpha(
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


def select_residual_alpha(
    train: pd.DataFrame,
    val: pd.DataFrame,
    token_cols: list[str],
    target_col: str,
    val_base_pred: np.ndarray,
    alphas: list[float],
    model_name: str,
    horizon: int,
    protocol: str,
    args: argparse.Namespace,
) -> tuple[float, float]:
    best_alpha = float(alphas[0])
    best_score = float("-inf")
    for alpha in alphas:
        model = fit_ridge(train, token_cols, target_col, float(alpha))
        pred = val_base_pred + model.predict(val[token_cols])
        dirs = direction_frame(val, pred, f"{model_name}_val", horizon, protocol)
        rows = evaluation_rows(dirs, args.min_assets, args.min_theme_assets, args.min_themes, args.long_short_fraction)
        summary = summarize_rows(rows)
        score = score_metric(summary, f"{model_name}_val", "raw_asset")
        if pd.notna(score) and score > best_score:
            best_alpha = float(alpha)
            best_score = float(score)
    return best_alpha, best_score


def evaluate_model(
    train_val: pd.DataFrame,
    test: pd.DataFrame,
    feature_cols: list[str],
    target_col: str,
    alpha: float,
    model_name: str,
    horizon: int,
    protocol: str,
) -> pd.DataFrame:
    model = fit_ridge(train_val, feature_cols, target_col, alpha)
    pred = model.predict(test[feature_cols])
    return direction_frame(test, pred, model_name, horizon, protocol)


def evaluate_horizon(
    frame: pd.DataFrame,
    horizon: int,
    protocol: str,
    base_cols: list[str],
    token_cols: list[str],
    args: argparse.Namespace,
) -> tuple[pd.DataFrame, list[dict]]:
    train = frame[frame["split"] == "train"].copy()
    val = frame[frame["split"] == "val"].copy()
    train_val = frame[frame["split"].isin(["train", "val"])].copy()
    test = frame[frame["split"] == "test"].copy()
    configs: list[dict] = []
    directions = []
    models = [
        ("flat_kline_direct", base_cols, "asset_train_target", "raw_asset"),
        ("p17_token_only", token_cols, "asset_train_target", "raw_asset"),
        ("p17_kline_token_direct", sorted(set(base_cols + token_cols)), "asset_train_target", "raw_asset"),
    ]
    for stem, cols, target_col, selection_metric in models:
        if not cols:
            continue
        alpha, val_score = select_alpha(
            train,
            val,
            cols,
            target_col,
            args.alphas,
            f"h{horizon}_{protocol}_{stem}",
            horizon,
            protocol,
            selection_metric,
            args,
        )
        model_name = f"h{horizon}_{protocol}_{stem}"
        directions.append(evaluate_model(train_val, test, cols, target_col, alpha, model_name, horizon, protocol))
        configs.append(
            {
                "horizon": horizon,
                "protocol": protocol,
                "model": model_name,
                "alpha": alpha,
                "val_selection_metric": selection_metric,
                "val_rankic": val_score,
                "feature_count": len(cols),
            }
        )

    baseline_alpha = next((row["alpha"] for row in configs if row["model"].endswith("flat_kline_direct")), args.alphas[0])
    baseline_model = fit_ridge(train_val, base_cols, "asset_train_target", float(baseline_alpha))
    train_val_baseline_pred = baseline_model.predict(train_val[base_cols])
    residual_train_val = train_val.copy()
    residual_train_val["p17_residual_target"] = residual_train_val["asset_train_target"].to_numpy(dtype=float) - train_val_baseline_pred

    train_baseline = fit_ridge(train, base_cols, "asset_train_target", float(baseline_alpha))
    train_base_pred = train_baseline.predict(train[base_cols])
    val_base_pred = train_baseline.predict(val[base_cols])
    residual_train = train.copy()
    residual_train["p17_residual_target"] = residual_train["asset_train_target"].to_numpy(dtype=float) - train_base_pred

    residual_alpha, residual_val_score = select_residual_alpha(
        residual_train,
        val,
        token_cols,
        "p17_residual_target",
        val_base_pred,
        args.alphas,
        f"h{horizon}_{protocol}_p17_token_residual",
        horizon,
        protocol,
        args,
    )
    residual_model = fit_ridge(residual_train_val, token_cols, "p17_residual_target", residual_alpha)
    test_pred = baseline_model.predict(test[base_cols]) + residual_model.predict(test[token_cols])
    directions.append(direction_frame(test, test_pred, f"h{horizon}_{protocol}_p17_token_residual", horizon, protocol))
    configs.append(
        {
            "horizon": horizon,
            "protocol": protocol,
            "model": f"h{horizon}_{protocol}_p17_token_residual",
            "alpha": residual_alpha,
            "val_selection_metric": "raw_asset",
            "val_rankic": residual_val_score,
            "feature_count": len(base_cols) + len(token_cols),
        }
    )
    return pd.concat(directions, ignore_index=True), configs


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
    features, token_cols = add_kline_token_language_features(features, [int(item) for item in args.token_windows])
    features = add_target_end_dates(features, horizons)
    features = add_hierarchical_targets(features, horizons)

    baseline_cols = [column for column in RETURN_VOL_FEATURES if column in features.columns]
    kline_cols = [column for column in finlite_feature_columns() if column in features.columns]
    base_cols = sorted(set(baseline_cols + kline_cols))
    token_cols = sorted([column for column in token_cols if column in features.columns])

    all_directions = []
    all_configs: list[dict] = []
    split_rows: list[dict] = []
    for protocol in ["purged_embargo"]:
        for horizon in horizons:
            frame = horizon_frame(features, horizon, sorted(set(base_cols + token_cols)), protocol, args.train_end, args.val_end)
            needed = ["asset_train_target"] + base_cols + token_cols
            frame = frame.dropna(subset=needed).copy()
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
                    "base_features": len(base_cols),
                    "token_features": len(token_cols),
                }
            )
            if not args.quiet:
                print(f"[P17] universe={args.universe} protocol={protocol} horizon={horizon}", flush=True)
            directions, configs = evaluate_horizon(frame, horizon, protocol, base_cols, token_cols, args)
            all_directions.append(directions)
            all_configs.extend(configs)

    directions_df = pd.concat(all_directions, ignore_index=True)
    rows = evaluation_rows(directions_df, args.min_assets, args.min_theme_assets, args.min_themes, args.long_short_fraction)
    summary = summarize_rows(rows)
    retention = retention_summary(summary)
    configs = pd.DataFrame(all_configs)
    split_summary = pd.DataFrame(split_rows)
    focus = retention[
        (retention["protocol"] == "purged_embargo")
        & retention["model"].str.contains("flat_kline_direct|p17_", regex=True)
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
    split_path = metrics_dir / f"{prefix}_split_summary.csv"
    report_path = metrics_dir / f"{prefix}_report.md"
    directions_df.to_csv(directions_path, index=False)
    rows.to_csv(rows_path, index=False)
    summary.to_csv(summary_path, index=False)
    retention.to_csv(retention_path, index=False)
    configs.to_csv(configs_path, index=False)
    split_summary.to_csv(split_path, index=False)

    report_lines = [
        "# P17 K-line Token Transition Language",
        "",
        f"data: `{args.data}`",
        f"universe: `{args.universe}`",
        f"horizons: `{', '.join(str(item) for item in horizons)}`",
        f"token_windows: `{', '.join(str(item) for item in args.token_windows)}`",
        "",
        "## Idea",
        "",
        "Build an interpretable, lightweight financial-language branch inspired by Kronos:",
        "",
        "```text",
        "daily K-line -> discrete token(direction, body, close-location, trend, volatility, shock)",
        "rolling token sequence -> entropy / transition / reversal / shock-after-move features",
        "```",
        "",
        "This is not a large learned tokenizer. It is a constrained finite-compute version that can be audited.",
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
        "Interpretation: research ranking output only, not investment advice.",
        "",
        f"Saved directions: `{directions_path}`",
        f"Saved window RankIC: `{rows_path}`",
        f"Saved summary: `{summary_path}`",
        f"Saved retention: `{retention_path}`",
        f"Saved configs: `{configs_path}`",
    ]
    report_path.write_text("\n".join(report_lines) + "\n", encoding="utf-8")
    print(safe_markdown_table(focus))
    print(f"\nSaved report: {report_path}")


if __name__ == "__main__":
    main()
