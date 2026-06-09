from __future__ import annotations

import argparse
import os
import sys
from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(PROJECT_ROOT / ".cache" / "matplotlib"))

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))
SCRIPT_ROOT = PROJECT_ROOT / "scripts"
if str(SCRIPT_ROOT) not in sys.path:
    sys.path.insert(0, str(SCRIPT_ROOT))

from summarize_rank_ic import summarize_by_model, summarize_rank_ic
from tsfm_finance.data.features import build_financial_features, finlite_feature_columns


RETURN_VOL_FEATURES = [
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
    "market_return",
    "market_return_mean_20",
    "market_realized_vol_20",
    "regional_market_return",
    "regional_market_return_mean_20",
    "regional_market_realized_vol_20",
    "theme_market_return",
    "theme_market_return_mean_20",
    "theme_market_realized_vol_20",
    "is_us_equity",
    "is_china_equity",
    "is_crypto",
]


@dataclass(frozen=True)
class ResidualConfig:
    name: str
    scale: float
    threshold: float
    threshold_quantile: float
    val_mean_rank_ic: float
    val_rank_ic_ir: float
    val_long_short_spread: float
    val_active_fraction: float
    fallback_to_baseline: bool = False


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train mid-horizon residual adaptation: baseline score + shrinked K-line residual."
    )
    parser.add_argument(
        "--data",
        default=str(PROJECT_ROOT / "data" / "processed" / "yfinance_personal_watchlist_daily_ohlcv_latest.csv"),
    )
    parser.add_argument("--horizons", type=int, nargs="+", default=[5, 10, 30, 90])
    parser.add_argument("--train-end", default="2021-12-31")
    parser.add_argument("--val-end", default="2023-12-31")
    parser.add_argument("--as-of-date", default=None)
    parser.add_argument("--allow-stale-days", type=int, default=0)
    parser.add_argument("--alphas", type=float, nargs="+", default=[0.01, 0.1, 1.0, 10.0, 100.0, 1000.0])
    parser.add_argument(
        "--scales",
        type=float,
        nargs="+",
        default=[0.0, 0.1, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0],
    )
    parser.add_argument("--gate-quantiles", type=float, nargs="+", default=[0.0, 0.5, 0.7, 0.8, 0.9, 0.95])
    parser.add_argument("--min-assets", type=int, default=5)
    parser.add_argument("--long-short-fraction", type=float, default=0.2)
    parser.add_argument("--top-k", type=int, default=12)
    parser.add_argument("--manifest", default=str(PROJECT_ROOT / "configs" / "stock_universes.csv"))
    parser.add_argument("--output-prefix", default="personal_watchlist_mid_horizon_residual")
    parser.add_argument("--quiet", action="store_true", help="Suppress per-horizon progress logs.")
    return parser.parse_args()


def load_manifest(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame(columns=["symbol", "name", "region", "theme", "baskets"])
    manifest = pd.read_csv(path)
    keep = [col for col in ["symbol", "name", "region", "theme", "baskets"] if col in manifest.columns]
    return manifest[keep].drop_duplicates("symbol")


def add_training_target(data: pd.DataFrame, target_col: str) -> pd.DataFrame:
    data = data.copy()
    grouped = data.groupby("date")[target_col]
    data["train_target"] = data[target_col] - grouped.transform("mean")
    return data


def fit_ridge(frame: pd.DataFrame, feature_cols: list[str], target_col: str, alpha: float):
    model = make_pipeline(StandardScaler(), Ridge(alpha=alpha))
    model.fit(frame[feature_cols], frame[target_col])
    return model


def direction_frame(frame: pd.DataFrame, pred: np.ndarray, model_name: str, horizon: int, active: np.ndarray | None = None) -> pd.DataFrame:
    out = frame[["symbol", "date", "target"]].copy()
    out = out.rename(columns={"date": "origin_date", "target": "true_return"})
    out["model"] = model_name
    out["horizon"] = horizon
    out["pred_return"] = np.asarray(pred, dtype=float)
    out["direction_correct"] = np.where(
        out["pred_return"] != 0,
        np.sign(out["true_return"]) == np.sign(out["pred_return"]),
        np.nan,
    )
    out["residual_active"] = np.asarray(active, dtype=bool) if active is not None else False
    out["split"] = frame["split"].to_numpy()
    return out[[
        "split",
        "symbol",
        "origin_date",
        "model",
        "horizon",
        "true_return",
        "pred_return",
        "direction_correct",
        "residual_active",
    ]]


def rankic_summary(directions: pd.DataFrame, min_assets: int, long_short_fraction: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = summarize_rank_ic(
        directions=directions,
        group_col="origin_date",
        min_assets=min_assets,
        long_short_fraction=long_short_fraction,
    )
    summary = summarize_by_model(rows)
    return rows, summary


def summary_score(directions: pd.DataFrame, min_assets: int, long_short_fraction: float) -> dict[str, float]:
    _, summary = rankic_summary(directions, min_assets=min_assets, long_short_fraction=long_short_fraction)
    if summary.empty:
        return {
            "mean_rank_ic": float("nan"),
            "rank_ic_ir": float("nan"),
            "mean_long_short_spread": float("nan"),
        }
    row = summary.iloc[0]
    return {
        "mean_rank_ic": float(row["mean_rank_ic"]),
        "rank_ic_ir": float(row["rank_ic_ir"]),
        "mean_long_short_spread": float(row["mean_long_short_spread"]),
    }


def choose_alpha_by_rankic(
    train: pd.DataFrame,
    val: pd.DataFrame,
    feature_cols: list[str],
    target_col: str,
    alphas: list[float],
    model_name: str,
    horizon: int,
    min_assets: int,
    long_short_fraction: float,
) -> float:
    best_alpha = alphas[0]
    best_score = float("-inf")
    for alpha in alphas:
        model = fit_ridge(train, feature_cols, target_col, alpha)
        pred = model.predict(val[feature_cols])
        directions = direction_frame(val, pred, model_name=model_name, horizon=horizon)
        score = summary_score(directions, min_assets, long_short_fraction)["mean_rank_ic"]
        if pd.notna(score) and score > best_score:
            best_alpha = alpha
            best_score = score
    return best_alpha


def active_mask(raw_residual_pred: np.ndarray, threshold: float, scale: float) -> np.ndarray:
    if scale == 0:
        return np.zeros(len(raw_residual_pred), dtype=bool)
    return np.abs(raw_residual_pred) >= threshold


def combine_prediction(baseline_pred: np.ndarray, residual_pred: np.ndarray, config: ResidualConfig) -> tuple[np.ndarray, np.ndarray]:
    if config.fallback_to_baseline or config.scale == 0:
        active = np.zeros(len(residual_pred), dtype=bool)
        return np.asarray(baseline_pred, dtype=float), active
    active = active_mask(residual_pred, config.threshold, config.scale)
    combined = np.asarray(baseline_pred, dtype=float).copy()
    combined[active] = combined[active] + config.scale * residual_pred[active]
    return combined, active


def calibrate_configs(
    val: pd.DataFrame,
    horizon: int,
    baseline_pred: np.ndarray,
    residual_pred: np.ndarray,
    baseline_config_score: dict[str, float],
    scales: list[float],
    gate_quantiles: list[float],
    min_assets: int,
    long_short_fraction: float,
) -> list[ResidualConfig]:
    configs: list[ResidualConfig] = [
        ResidualConfig(
            name="baseline_only",
            scale=0.0,
            threshold=0.0,
            threshold_quantile=0.0,
            val_mean_rank_ic=baseline_config_score["mean_rank_ic"],
            val_rank_ic_ir=baseline_config_score["rank_ic_ir"],
            val_long_short_spread=baseline_config_score["mean_long_short_spread"],
            val_active_fraction=0.0,
            fallback_to_baseline=True,
        )
    ]
    abs_resid = np.abs(residual_pred)
    for quantile in gate_quantiles:
        threshold = float(np.quantile(abs_resid, quantile))
        for scale in scales:
            active = active_mask(residual_pred, threshold, scale)
            pred = np.asarray(baseline_pred, dtype=float).copy()
            pred[active] = pred[active] + scale * residual_pred[active]
            name = "residual_global" if quantile == 0.0 else "residual_confidence_gate"
            directions = direction_frame(val, pred, model_name=f"h{horizon}_{name}", horizon=horizon, active=active)
            score = summary_score(directions, min_assets, long_short_fraction)
            configs.append(
                ResidualConfig(
                    name=name,
                    scale=float(scale),
                    threshold=threshold,
                    threshold_quantile=float(quantile),
                    val_mean_rank_ic=score["mean_rank_ic"],
                    val_rank_ic_ir=score["rank_ic_ir"],
                    val_long_short_spread=score["mean_long_short_spread"],
                    val_active_fraction=float(active.mean()),
                    fallback_to_baseline=False,
                )
            )
    configs.sort(
        key=lambda item: (
            -np.nan_to_num(item.val_mean_rank_ic, nan=-999.0),
            -np.nan_to_num(item.val_long_short_spread, nan=-999.0),
            -item.val_active_fraction,
        )
    )
    best = configs[0]
    if not pd.notna(best.val_mean_rank_ic) or best.val_mean_rank_ic <= baseline_config_score["mean_rank_ic"]:
        configs.append(
            ResidualConfig(
                name="validated_residual_or_baseline",
                scale=0.0,
                threshold=best.threshold,
                threshold_quantile=best.threshold_quantile,
                val_mean_rank_ic=baseline_config_score["mean_rank_ic"],
                val_rank_ic_ir=baseline_config_score["rank_ic_ir"],
                val_long_short_spread=baseline_config_score["mean_long_short_spread"],
                val_active_fraction=0.0,
                fallback_to_baseline=True,
            )
        )
    else:
        configs.append(
            ResidualConfig(
                name="validated_residual_or_baseline",
                scale=best.scale,
                threshold=best.threshold,
                threshold_quantile=best.threshold_quantile,
                val_mean_rank_ic=best.val_mean_rank_ic,
                val_rank_ic_ir=best.val_rank_ic_ir,
                val_long_short_spread=best.val_long_short_spread,
                val_active_fraction=best.val_active_fraction,
                fallback_to_baseline=False,
            )
        )
    return configs


def select_latest_rows(features: pd.DataFrame, feature_cols: list[str], as_of: pd.Timestamp, allow_stale_days: int) -> pd.DataFrame:
    min_date = as_of - pd.Timedelta(days=allow_stale_days)
    rows: list[pd.Series] = []
    for _, symbol_frame in features.groupby("symbol", sort=False):
        usable = symbol_frame[symbol_frame["date"] <= as_of].sort_values("date")
        if usable.empty:
            continue
        latest = usable.iloc[-1]
        if pd.Timestamp(latest["date"]) < min_date:
            continue
        if latest[feature_cols].isna().any():
            continue
        rows.append(latest)
    if not rows:
        raise ValueError("No latest rows available for scoring.")
    return pd.DataFrame(rows).reset_index(drop=True)


def add_rank_scores(
    scores: pd.DataFrame,
    score_col: str = "pred_relative_return_score",
    group_cols: list[str] | None = None,
) -> pd.DataFrame:
    out = scores.copy()
    group_cols = group_cols or ["horizon"]
    out["rank"] = out.groupby(group_cols)[score_col].rank(ascending=False, method="min").astype(int)
    counts = out.groupby(group_cols)["symbol"].transform("count")
    out["percentile"] = 1.0 - (out["rank"] - 1.0) / (counts - 1.0).clip(lower=1.0)
    out["signal_bucket"] = "neutral_watchlist"
    top_cut = np.ceil(counts * 0.2)
    bottom_cut = counts - np.ceil(counts * 0.2)
    out.loc[out["rank"] <= top_cut, "signal_bucket"] = "top_relative_strength_watchlist"
    out.loc[out["rank"] > bottom_cut, "signal_bucket"] = "bottom_relative_strength_watchlist"
    return out.sort_values(group_cols + ["rank", "symbol"]).reset_index(drop=True)


def attach_manifest(scores: pd.DataFrame, manifest: pd.DataFrame) -> pd.DataFrame:
    if manifest.empty:
        return scores
    out = scores.merge(manifest, on="symbol", how="left")
    front = [
        col
        for col in ["horizon", "model", "rank", "symbol", "name", "theme", "as_of_date", "close"]
        if col in out.columns
    ]
    return out[front + [col for col in out.columns if col not in front]]


def safe_markdown_table(frame: pd.DataFrame) -> str:
    columns = list(frame.columns)
    lines = [
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join(["---"] * len(columns)) + " |",
    ]
    for _, row in frame.iterrows():
        values: list[str] = []
        for column in columns:
            value = row[column]
            if isinstance(value, float):
                values.append("" if np.isnan(value) else f"{value:.6g}")
            else:
                values.append(str(value))
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines)


def main() -> None:
    args = parse_args()
    raw = pd.read_csv(args.data)
    raw["date"] = pd.to_datetime(raw["date"])
    for column in ["open", "high", "low", "close", "volume"]:
        raw[column] = pd.to_numeric(raw[column], errors="coerce")
    raw = raw.dropna(subset=["open", "high", "low", "close"]).copy()
    as_of = pd.Timestamp(args.as_of_date) if args.as_of_date else pd.Timestamp(raw["date"].max())
    raw = raw[raw["date"] <= as_of].copy()

    features = build_financial_features(
        raw,
        horizons=args.horizons,
        market_symbols=sorted(raw["symbol"].unique()),
        train_end=args.train_end,
        val_end=args.val_end,
    )
    baseline_feature_cols = [col for col in RETURN_VOL_FEATURES if col in features.columns]
    kline_feature_cols = [col for col in finlite_feature_columns() if col in features.columns]
    if not baseline_feature_cols or not kline_feature_cols:
        raise SystemExit("Missing baseline or K-line feature columns.")

    metrics_dir = PROJECT_ROOT / "results" / "metrics"
    scores_dir = PROJECT_ROOT / "results" / "scores"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    scores_dir.mkdir(parents=True, exist_ok=True)

    all_directions: list[pd.DataFrame] = []
    all_rankic_rows: list[pd.DataFrame] = []
    all_summaries: list[pd.DataFrame] = []
    calibration_rows: list[dict] = []
    latest_rows: list[pd.DataFrame] = []
    latest_all_model_rows: list[pd.DataFrame] = []
    manifest = load_manifest(Path(args.manifest))

    for horizon in args.horizons:
        target_col = f"target_return_{horizon}"
        if target_col not in features.columns:
            raise SystemExit(f"Missing target column: {target_col}")
        feature_cols_needed = sorted(set(baseline_feature_cols + kline_feature_cols))
        data = features.dropna(subset=feature_cols_needed + [target_col]).copy()
        data = data.rename(columns={target_col: "target"})
        data = add_training_target(data, "target")
        train = data[data["split"] == "train"].copy()
        val = data[data["split"] == "val"].copy()
        train_val = data[data["split"].isin(["train", "val"])].copy()
        test = data[data["split"] == "test"].copy()
        if train.empty or val.empty or test.empty:
            raise SystemExit(f"Expected non-empty train/val/test for h={horizon}.")
        if not args.quiet:
            print(
                f"[P2] h={horizon}: train={len(train)} val={len(val)} test={len(test)} "
                f"assets={data['symbol'].nunique()} features={len(kline_feature_cols)}",
                flush=True,
            )

        baseline_alpha = choose_alpha_by_rankic(
            train,
            val,
            baseline_feature_cols,
            "train_target",
            args.alphas,
            model_name=f"h{horizon}_baseline_val",
            horizon=horizon,
            min_assets=args.min_assets,
            long_short_fraction=args.long_short_fraction,
        )
        baseline_train_model = fit_ridge(train, baseline_feature_cols, "train_target", baseline_alpha)
        baseline_train_pred = baseline_train_model.predict(train[baseline_feature_cols])
        baseline_val_pred = baseline_train_model.predict(val[baseline_feature_cols])
        baseline_val_dir = direction_frame(val, baseline_val_pred, f"h{horizon}_return_vol_baseline", horizon)
        baseline_val_score = summary_score(baseline_val_dir, args.min_assets, args.long_short_fraction)

        residual_train = train.copy()
        residual_train["residual_target"] = residual_train["train_target"].to_numpy(dtype=float) - baseline_train_pred
        residual_alpha = choose_alpha_by_rankic(
            residual_train,
            val.assign(residual_target=0.0),
            kline_feature_cols,
            "residual_target",
            args.alphas,
            model_name=f"h{horizon}_residual_val",
            horizon=horizon,
            min_assets=args.min_assets,
            long_short_fraction=args.long_short_fraction,
        )
        # choose_alpha_by_rankic cannot know the baseline combination, so redo residual alpha selection on combined validation scores.
        best_residual_alpha = args.alphas[0]
        best_residual_score = float("-inf")
        for alpha in args.alphas:
            residual_model = fit_ridge(residual_train, kline_feature_cols, "residual_target", alpha)
            val_residual_pred = residual_model.predict(val[kline_feature_cols])
            combined = baseline_val_pred + val_residual_pred
            val_dir = direction_frame(val, combined, f"h{horizon}_residual_alpha_val", horizon)
            score = summary_score(val_dir, args.min_assets, args.long_short_fraction)["mean_rank_ic"]
            if pd.notna(score) and score > best_residual_score:
                best_residual_alpha = alpha
                best_residual_score = score
        residual_alpha = best_residual_alpha
        residual_train_model = fit_ridge(residual_train, kline_feature_cols, "residual_target", residual_alpha)
        residual_val_pred = residual_train_model.predict(val[kline_feature_cols])

        configs = calibrate_configs(
            val=val,
            horizon=horizon,
            baseline_pred=baseline_val_pred,
            residual_pred=residual_val_pred,
            baseline_config_score=baseline_val_score,
            scales=args.scales,
            gate_quantiles=args.gate_quantiles,
            min_assets=args.min_assets,
            long_short_fraction=args.long_short_fraction,
        )
        baseline_config = next(config for config in configs if config.name == "baseline_only")
        best_global = next(config for config in configs if config.name == "residual_global")
        best_gate = next(config for config in configs if config.name == "residual_confidence_gate")
        validated_config = configs[-1]
        if not args.quiet:
            print(
                f"[P2] h={horizon}: baseline_alpha={baseline_alpha:g} "
                f"residual_alpha={residual_alpha:g} validated={validated_config.name} "
                f"scale={validated_config.scale:g} gate_q={validated_config.threshold_quantile:g} "
                f"val_rank_ic={validated_config.val_mean_rank_ic:.6f}",
                flush=True,
            )
        config_map = {
            f"h{horizon}_return_vol_baseline": baseline_config,
            f"h{horizon}_kline_residual_raw": ResidualConfig(
                name="residual_raw",
                scale=1.0,
                threshold=0.0,
                threshold_quantile=0.0,
                val_mean_rank_ic=best_residual_score,
                val_rank_ic_ir=float("nan"),
                val_long_short_spread=float("nan"),
                val_active_fraction=1.0,
            ),
            f"h{horizon}_kline_residual_global": best_global,
            f"h{horizon}_kline_residual_gate": best_gate,
            f"h{horizon}_validated_residual_or_baseline": validated_config,
        }

        kline_alpha = choose_alpha_by_rankic(
            train,
            val,
            kline_feature_cols,
            "train_target",
            args.alphas,
            model_name=f"h{horizon}_kline_direct_val",
            horizon=horizon,
            min_assets=args.min_assets,
            long_short_fraction=args.long_short_fraction,
        )

        baseline_final = fit_ridge(train_val, baseline_feature_cols, "train_target", baseline_alpha)
        baseline_train_val_pred = baseline_final.predict(train_val[baseline_feature_cols])
        residual_train_val = train_val.copy()
        residual_train_val["residual_target"] = residual_train_val["train_target"].to_numpy(dtype=float) - baseline_train_val_pred
        residual_final = fit_ridge(residual_train_val, kline_feature_cols, "residual_target", residual_alpha)
        kline_final = fit_ridge(train_val, kline_feature_cols, "train_target", kline_alpha)

        baseline_test_pred = baseline_final.predict(test[baseline_feature_cols])
        residual_test_pred = residual_final.predict(test[kline_feature_cols])
        kline_test_pred = kline_final.predict(test[kline_feature_cols])

        horizon_directions: list[pd.DataFrame] = [
            direction_frame(test, baseline_test_pred, f"h{horizon}_return_vol_baseline", horizon),
            direction_frame(test, kline_test_pred, f"h{horizon}_kline_direct", horizon),
        ]
        for model_name, config in config_map.items():
            if model_name == f"h{horizon}_return_vol_baseline":
                continue
            pred, active = combine_prediction(baseline_test_pred, residual_test_pred, config)
            horizon_directions.append(direction_frame(test, pred, model_name, horizon, active=active))

        directions = pd.concat(horizon_directions, ignore_index=True)
        rankic_rows, summary = rankic_summary(directions, args.min_assets, args.long_short_fraction)
        rankic_rows["horizon"] = horizon
        summary["horizon"] = horizon
        all_directions.append(directions)
        all_rankic_rows.append(rankic_rows)
        all_summaries.append(summary)

        for name, config in config_map.items():
            calibration_rows.append(
                {
                    "horizon": horizon,
                    "model": name,
                    "baseline_alpha": baseline_alpha,
                    "residual_alpha": residual_alpha,
                    "val_baseline_rank_ic": baseline_val_score["mean_rank_ic"],
                    "val_mean_rank_ic": config.val_mean_rank_ic,
                    "val_rank_ic_lift_vs_baseline": config.val_mean_rank_ic - baseline_val_score["mean_rank_ic"],
                    "val_rank_ic_ir": config.val_rank_ic_ir,
                    "val_long_short_spread": config.val_long_short_spread,
                    "val_active_fraction": config.val_active_fraction,
                    "residual_scale": config.scale,
                    "residual_threshold": config.threshold,
                    "residual_threshold_quantile": config.threshold_quantile,
                    "fallback_to_baseline": config.fallback_to_baseline,
                }
            )
        calibration_rows.append(
            {
                "horizon": horizon,
                "model": f"h{horizon}_kline_direct",
                "baseline_alpha": baseline_alpha,
                "residual_alpha": np.nan,
                "val_baseline_rank_ic": baseline_val_score["mean_rank_ic"],
                "val_mean_rank_ic": np.nan,
                "val_rank_ic_lift_vs_baseline": np.nan,
                "val_rank_ic_ir": np.nan,
                "val_long_short_spread": np.nan,
                "val_active_fraction": 1.0,
                "residual_scale": np.nan,
                "residual_threshold": np.nan,
                "residual_threshold_quantile": np.nan,
                "fallback_to_baseline": False,
            }
        )

        latest = select_latest_rows(features, feature_cols_needed, as_of, args.allow_stale_days)
        latest_baseline = baseline_final.predict(latest[baseline_feature_cols])
        latest_residual = residual_final.predict(latest[kline_feature_cols])
        latest_kline_direct = kline_final.predict(latest[kline_feature_cols])
        latest_pred, latest_active = combine_prediction(latest_baseline, latest_residual, validated_config)

        def make_latest_score_frame(
            model_suffix: str,
            pred: np.ndarray,
            active: np.ndarray,
            residual_scale: float,
            residual_threshold_quantile: float,
        ) -> pd.DataFrame:
            scored = latest[["symbol", "date", "close", "volume"]].copy()
            scored = scored.rename(columns={"date": "as_of_date"})
            scored["as_of_date"] = pd.to_datetime(scored["as_of_date"]).dt.date.astype(str)
            scored["horizon"] = horizon
            scored["model"] = f"h{horizon}_{model_suffix}"
            scored["baseline_score"] = latest_baseline
            scored["raw_residual_score"] = latest_residual
            scored["pred_relative_return_score"] = pred
            scored["residual_active"] = active
            scored["residual_scale"] = residual_scale
            scored["residual_threshold_quantile"] = residual_threshold_quantile
            return scored

        latest_rows.append(
            make_latest_score_frame(
                "validated_residual_or_baseline",
                latest_pred,
                latest_active,
                validated_config.scale,
                validated_config.threshold_quantile,
            )
        )
        latest_all_model_rows.extend(
            [
                make_latest_score_frame(
                    "return_vol_baseline",
                    latest_baseline,
                    np.zeros(len(latest), dtype=bool),
                    0.0,
                    0.0,
                ),
                make_latest_score_frame(
                    "kline_direct",
                    latest_kline_direct,
                    np.ones(len(latest), dtype=bool),
                    np.nan,
                    np.nan,
                ),
                make_latest_score_frame(
                    "kline_residual_raw",
                    latest_baseline + latest_residual,
                    np.ones(len(latest), dtype=bool),
                    1.0,
                    0.0,
                ),
                make_latest_score_frame(
                    "validated_residual_or_baseline",
                    latest_pred,
                    latest_active,
                    validated_config.scale,
                    validated_config.threshold_quantile,
                ),
            ]
        )

    directions_all = pd.concat(all_directions, ignore_index=True)
    rankic_all = pd.concat(all_rankic_rows, ignore_index=True)
    summary_all = pd.concat(all_summaries, ignore_index=True)
    calibration = pd.DataFrame(calibration_rows)
    latest_scores = add_rank_scores(pd.concat(latest_rows, ignore_index=True))
    latest_all_model_scores = add_rank_scores(
        pd.concat(latest_all_model_rows, ignore_index=True),
        group_cols=["horizon", "model"],
    )
    latest_scores = attach_manifest(latest_scores, manifest)
    latest_all_model_scores = attach_manifest(latest_all_model_scores, manifest)

    prefix = args.output_prefix
    directions_path = metrics_dir / f"{prefix}_directions.csv"
    rankic_path = metrics_dir / f"{prefix}_rankic.csv"
    summary_path = metrics_dir / f"{prefix}_rankic_summary.csv"
    calibration_path = metrics_dir / f"{prefix}_calibration.csv"
    score_path = scores_dir / f"{prefix}_{as_of.date().isoformat()}_scores.csv"
    all_model_score_path = scores_dir / f"{prefix}_{as_of.date().isoformat()}_all_model_scores.csv"
    report_path = metrics_dir / f"{prefix}_report.md"
    directions_all.to_csv(directions_path, index=False)
    rankic_all.to_csv(rankic_path, index=False)
    summary_all.sort_values(["horizon", "mean_rank_ic"], ascending=[True, False]).to_csv(summary_path, index=False)
    calibration.to_csv(calibration_path, index=False)
    latest_scores.to_csv(score_path, index=False)
    latest_all_model_scores.to_csv(all_model_score_path, index=False)

    display = summary_all[
        [
            "horizon",
            "model",
            "mean_rank_ic",
            "median_rank_ic",
            "positive_rank_ic_rate",
            "rank_ic_ir",
            "mean_long_short_spread",
            "mean_directional_accuracy",
        ]
    ].sort_values(["horizon", "mean_rank_ic"], ascending=[True, False])
    top_scores = latest_scores.groupby("horizon", group_keys=False).head(args.top_k)
    report_lines = [
        "# Mid-horizon Residual Adaptation",
        "",
        f"data: `{args.data}`",
        f"as_of_date: `{as_of.date().isoformat()}`",
        "baseline: `return_vol_ridge`",
        "residual: `kline_v2_ridge` trained on cross-sectional demean residual",
        "selection: validation RankIC chooses alpha, shrink scale, and confidence gate.",
        "",
        "## Test RankIC Summary",
        "",
        safe_markdown_table(display),
        "",
        "## Calibration",
        "",
        safe_markdown_table(
            calibration[
                [
                    "horizon",
                    "model",
                    "val_baseline_rank_ic",
                    "val_mean_rank_ic",
                    "val_rank_ic_lift_vs_baseline",
                    "val_active_fraction",
                    "residual_scale",
                    "residual_threshold_quantile",
                    "fallback_to_baseline",
                ]
            ]
        ),
        "",
        "## Latest Top Scores",
        "",
        safe_markdown_table(
            top_scores[
                [
                    col
                    for col in [
                        "horizon",
                        "rank",
                        "symbol",
                        "name",
                        "theme",
                        "close",
                        "pred_relative_return_score",
                        "baseline_score",
                        "raw_residual_score",
                        "residual_active",
                        "percentile",
                        "signal_bucket",
                    ]
                    if col in top_scores.columns
                ]
            ]
        ),
        "",
        "Interpretation: research ranking output only, not investment advice.",
        "",
        f"All-model latest score file: `{all_model_score_path}`",
    ]
    report_path.write_text("\n".join(report_lines) + "\n", encoding="utf-8")

    print(display.to_string(index=False))
    print(f"\nSaved directions: {directions_path}")
    print(f"Saved RankIC rows: {rankic_path}")
    print(f"Saved RankIC summary: {summary_path}")
    print(f"Saved calibration: {calibration_path}")
    print(f"Saved latest scores: {score_path}")
    print(f"Saved all-model latest scores: {all_model_score_path}")
    print(f"Saved report: {report_path}")


if __name__ == "__main__":
    main()
