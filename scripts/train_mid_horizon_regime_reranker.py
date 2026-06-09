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

from train_mid_horizon_residual_adaptation import (
    RETURN_VOL_FEATURES,
    add_rank_scores,
    add_training_target,
    attach_manifest,
    choose_alpha_by_rankic,
    direction_frame,
    fit_ridge,
    load_manifest,
    rankic_summary,
    safe_markdown_table,
    select_latest_rows,
    summary_score,
)
from tsfm_finance.data.features import build_financial_features, finlite_feature_columns


SOURCE_COLUMNS = {
    "return_vol_baseline": "score_return_vol_baseline",
    "kline_direct": "score_kline_direct",
    "kline_residual_raw": "score_kline_residual_raw",
}

REGIME_FEATURES = [
    "kline_trend_strength_20",
    "kline_trend_regime_20",
    "kline_volatility_regime_60",
    "kline_volume_shock_regime",
    "kline_range_shock_regime",
    "kline_gap_shock_regime",
    "kline_trend_volume_alignment",
    "volume_z_20",
    "kline_return_z_20",
    "kline_reversal_pressure",
    "return_std_20",
    "realized_vol_20",
    "market_return_mean_20",
    "theme_market_return_mean_20",
    "theme_excess_return",
    "is_china_equity",
    "is_china_ai_tech",
]


@dataclass(frozen=True)
class MetaBlendConfig:
    alpha: float
    blend_weight: float
    anchor_source: str
    val_mean_rank_ic: float
    val_rank_ic_ir: float
    val_long_short_spread: float


@dataclass(frozen=True)
class RegimeSelectorConfig:
    fallback_source: str
    residual_confidence_quantile: float
    residual_confidence_threshold: float
    min_regime_rows: int
    mapped_regime_count: int
    val_rank_error: float


@dataclass(frozen=True)
class DirectRawBlendConfig:
    blend_weight: float
    val_mean_rank_ic: float
    val_rank_ic_ir: float
    val_long_short_spread: float
    residual_confidence_threshold: float = float("nan")
    mapped_regime_count: int = 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="P3 regime-aware reranker over baseline, direct K-line, and raw residual signals."
    )
    parser.add_argument(
        "--data",
        default=str(PROJECT_ROOT / "data" / "processed" / "yfinance_personal_watchlist_daily_ohlcv_latest.csv"),
    )
    parser.add_argument("--horizons", type=int, nargs="+", default=[5, 10, 30, 90])
    parser.add_argument("--train-end", default="2021-12-31")
    parser.add_argument("--val-end", default="2023-12-31")
    parser.add_argument("--meta-train-end", default="2022-12-31")
    parser.add_argument("--as-of-date", default=None)
    parser.add_argument("--allow-stale-days", type=int, default=0)
    parser.add_argument("--base-alphas", type=float, nargs="+", default=[0.01, 0.1, 1.0, 10.0, 100.0, 1000.0])
    parser.add_argument("--meta-alphas", type=float, nargs="+", default=[0.01, 0.1, 1.0, 10.0, 100.0, 1000.0])
    parser.add_argument("--blend-weights", type=float, nargs="+", default=[0.0, 0.25, 0.5, 0.75, 1.0, 1.25])
    parser.add_argument("--direct-raw-blend-weights", type=float, nargs="+", default=[0.0, 0.25, 0.5, 0.75, 1.0])
    parser.add_argument("--residual-confidence-quantile", type=float, default=0.7)
    parser.add_argument("--min-regime-rows", type=int, default=160)
    parser.add_argument("--min-assets", type=int, default=5)
    parser.add_argument("--long-short-fraction", type=float, default=0.2)
    parser.add_argument("--top-k", type=int, default=12)
    parser.add_argument("--manifest", default=str(PROJECT_ROOT / "configs" / "stock_universes.csv"))
    parser.add_argument("--output-prefix", default="personal_watchlist_mid_horizon_regime_reranker")
    parser.add_argument(
        "--purge-label-overlap",
        action="store_true",
        help="Remove train/val rows whose target_end_date crosses the split boundary.",
    )
    parser.add_argument(
        "--embargo-test-by-horizon",
        action="store_true",
        help="Drop the first h origin dates from the test split for each horizon.",
    )
    parser.add_argument("--quiet", action="store_true")
    return parser.parse_args()


def make_source_frame(
    frame: pd.DataFrame,
    baseline_pred: np.ndarray,
    direct_pred: np.ndarray,
    residual_pred: np.ndarray,
) -> pd.DataFrame:
    out = frame[["symbol", "date", "split", "target"]].copy()
    out["score_return_vol_baseline"] = np.asarray(baseline_pred, dtype=float)
    out["score_kline_direct"] = np.asarray(direct_pred, dtype=float)
    out["score_kline_residual"] = np.asarray(residual_pred, dtype=float)
    out["score_kline_residual_raw"] = out["score_return_vol_baseline"] + out["score_kline_residual"]
    for column in REGIME_FEATURES:
        out[column] = pd.to_numeric(frame[column], errors="coerce") if column in frame.columns else 0.0
    return out.fillna(0.0)


def add_target_end_date(data: pd.DataFrame, horizon: int) -> pd.DataFrame:
    out = data.sort_values(["symbol", "date"]).copy()
    out["target_end_date"] = out.groupby("symbol")["date"].shift(-int(horizon))
    return out


def apply_purge_and_embargo(
    data: pd.DataFrame,
    horizon: int,
    train_end: str,
    val_end: str,
    purge_label_overlap: bool,
    embargo_test_by_horizon: bool,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, int]]:
    train_end_ts = pd.Timestamp(train_end)
    val_end_ts = pd.Timestamp(val_end)
    train = data[data["split"] == "train"].copy()
    val = data[data["split"] == "val"].copy()
    train_val = data[data["split"].isin(["train", "val"])].copy()
    test = data[data["split"] == "test"].copy()
    stats = {
        "train_before": len(train),
        "val_before": len(val),
        "train_val_before": len(train_val),
        "test_before": len(test),
        "train_purged": 0,
        "val_purged": 0,
        "train_val_purged": 0,
        "test_embargoed": 0,
    }
    if purge_label_overlap:
        train_keep = train["target_end_date"] <= train_end_ts
        val_keep = val["target_end_date"] <= val_end_ts
        train_val_keep = train_val["target_end_date"] <= val_end_ts
        stats["train_purged"] = int((~train_keep).sum())
        stats["val_purged"] = int((~val_keep).sum())
        stats["train_val_purged"] = int((~train_val_keep).sum())
        train = train[train_keep].copy()
        val = val[val_keep].copy()
        train_val = train_val[train_val_keep].copy()
    if embargo_test_by_horizon and not test.empty:
        test_dates = pd.Series(sorted(test["date"].dropna().unique()))
        embargo_dates = set(test_dates.iloc[: int(horizon)].tolist())
        before = len(test)
        test = test[~test["date"].isin(embargo_dates)].copy()
        stats["test_embargoed"] = before - len(test)
    return train, val, train_val, test, stats


def make_latest_source_frame(
    frame: pd.DataFrame,
    baseline_pred: np.ndarray,
    direct_pred: np.ndarray,
    residual_pred: np.ndarray,
) -> pd.DataFrame:
    out = frame[["symbol", "date", "close", "volume"]].copy()
    out = out.rename(columns={"date": "as_of_date"})
    out["score_return_vol_baseline"] = np.asarray(baseline_pred, dtype=float)
    out["score_kline_direct"] = np.asarray(direct_pred, dtype=float)
    out["score_kline_residual"] = np.asarray(residual_pred, dtype=float)
    out["score_kline_residual_raw"] = out["score_return_vol_baseline"] + out["score_kline_residual"]
    for column in REGIME_FEATURES:
        out[column] = pd.to_numeric(frame[column], errors="coerce") if column in frame.columns else 0.0
    return out.fillna(0.0)


def add_meta_features(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    out["score_direct_minus_raw"] = out["score_kline_direct"] - out["score_kline_residual_raw"]
    out["score_direct_minus_baseline"] = out["score_kline_direct"] - out["score_return_vol_baseline"]
    out["score_raw_minus_baseline"] = out["score_kline_residual_raw"] - out["score_return_vol_baseline"]
    out["score_abs_residual"] = out["score_kline_residual"].abs()
    out["score_abs_disagreement"] = out["score_direct_minus_raw"].abs()

    interaction_regimes = [
        "kline_trend_strength_20",
        "kline_trend_regime_20",
        "kline_volatility_regime_60",
        "kline_volume_shock_regime",
        "kline_gap_shock_regime",
        "kline_trend_volume_alignment",
        "is_china_ai_tech",
    ]
    for source_name, score_col in SOURCE_COLUMNS.items():
        for regime_col in interaction_regimes:
            out[f"{source_name}_x_{regime_col}"] = out[score_col] * out[regime_col]
    return out.replace([np.inf, -np.inf], np.nan).fillna(0.0)


def meta_feature_columns(frame: pd.DataFrame) -> list[str]:
    excluded = {"symbol", "date", "as_of_date", "split", "target", "close", "volume"}
    return [column for column in frame.columns if column not in excluded]


def source_prediction(frame: pd.DataFrame, source: str) -> np.ndarray:
    return frame[SOURCE_COLUMNS[source]].to_numpy(dtype=float)


def evaluate_prediction(
    frame: pd.DataFrame,
    pred: np.ndarray,
    model_name: str,
    horizon: int,
    min_assets: int,
    long_short_fraction: float,
) -> dict[str, float]:
    directions = direction_frame(frame, pred, model_name=model_name, horizon=horizon)
    return summary_score(directions, min_assets=min_assets, long_short_fraction=long_short_fraction)


def fit_meta_blend(
    val_source: pd.DataFrame,
    horizon: int,
    meta_train_end: pd.Timestamp,
    meta_alphas: list[float],
    blend_weights: list[float],
    min_assets: int,
    long_short_fraction: float,
) -> tuple[object, MetaBlendConfig, list[str]]:
    val_meta = add_meta_features(val_source)
    feature_cols = meta_feature_columns(val_meta)
    meta_train = val_meta[val_meta["date"] <= meta_train_end].copy()
    meta_val = val_meta[val_meta["date"] > meta_train_end].copy()
    if meta_train.empty or meta_val.empty:
        midpoint = int(len(val_meta) * 0.5)
        meta_train = val_meta.iloc[:midpoint].copy()
        meta_val = val_meta.iloc[midpoint:].copy()
    if meta_train.empty or meta_val.empty:
        raise ValueError("Meta train/validation split is empty.")

    best_model = None
    best_config: MetaBlendConfig | None = None
    for alpha in meta_alphas:
        model = make_pipeline(StandardScaler(), Ridge(alpha=alpha))
        model.fit(meta_train[feature_cols], meta_train["target"])
        meta_pred = model.predict(meta_val[feature_cols])
        for anchor_source in SOURCE_COLUMNS:
            anchor_pred = source_prediction(meta_val, anchor_source)
            for blend_weight in blend_weights:
                pred = (1.0 - blend_weight) * anchor_pred + blend_weight * meta_pred
                score = evaluate_prediction(
                    meta_val,
                    pred,
                    model_name=f"h{horizon}_p3_meta_blend_val",
                    horizon=horizon,
                    min_assets=min_assets,
                    long_short_fraction=long_short_fraction,
                )
                config = MetaBlendConfig(
                    alpha=float(alpha),
                    blend_weight=float(blend_weight),
                    anchor_source=anchor_source,
                    val_mean_rank_ic=score["mean_rank_ic"],
                    val_rank_ic_ir=score["rank_ic_ir"],
                    val_long_short_spread=score["mean_long_short_spread"],
                )
                key = (
                    np.nan_to_num(config.val_mean_rank_ic, nan=-999.0),
                    np.nan_to_num(config.val_long_short_spread, nan=-999.0),
                    -abs(config.blend_weight - 1.0),
                )
                if best_config is None:
                    best_model = model
                    best_config = config
                    best_key = key
                elif key > best_key:
                    best_model = model
                    best_config = config
                    best_key = key

    if best_config is None:
        raise ValueError("No meta blend candidate was evaluated.")

    final_model = make_pipeline(StandardScaler(), Ridge(alpha=best_config.alpha))
    final_model.fit(val_meta[feature_cols], val_meta["target"])
    return final_model, best_config, feature_cols


def meta_blend_predict(frame: pd.DataFrame, model: object, feature_cols: list[str], config: MetaBlendConfig) -> np.ndarray:
    meta_frame = add_meta_features(frame)
    meta_pred = model.predict(meta_frame[feature_cols])
    anchor_pred = source_prediction(meta_frame, config.anchor_source)
    return (1.0 - config.blend_weight) * anchor_pred + config.blend_weight * meta_pred


def direct_raw_blend_prediction(frame: pd.DataFrame, weight: float) -> np.ndarray:
    direct = frame["score_kline_direct"].to_numpy(dtype=float)
    raw = frame["score_kline_residual_raw"].to_numpy(dtype=float)
    return (1.0 - weight) * direct + weight * raw


def fit_direct_raw_blend(
    val_source: pd.DataFrame,
    horizon: int,
    blend_weights: list[float],
    min_assets: int,
    long_short_fraction: float,
) -> DirectRawBlendConfig:
    best_config: DirectRawBlendConfig | None = None
    best_key: tuple[float, float, float] | None = None
    for weight in blend_weights:
        pred = direct_raw_blend_prediction(val_source, weight)
        score = evaluate_prediction(
            val_source,
            pred,
            model_name=f"h{horizon}_p3_direct_raw_blend_val",
            horizon=horizon,
            min_assets=min_assets,
            long_short_fraction=long_short_fraction,
        )
        config = DirectRawBlendConfig(
            blend_weight=float(weight),
            val_mean_rank_ic=score["mean_rank_ic"],
            val_rank_ic_ir=score["rank_ic_ir"],
            val_long_short_spread=score["mean_long_short_spread"],
        )
        key = (
            np.nan_to_num(config.val_mean_rank_ic, nan=-999.0),
            np.nan_to_num(config.val_long_short_spread, nan=-999.0),
            -abs(config.blend_weight - 0.5),
        )
        if best_config is None or key > best_key:
            best_config = config
            best_key = key
    if best_config is None:
        raise ValueError("No direct/raw blend candidate was evaluated.")
    return best_config


def add_regime_key(frame: pd.DataFrame, residual_threshold: float) -> pd.DataFrame:
    out = frame.copy()
    trend = out["kline_trend_regime_20"].round().clip(-1, 1).astype(int)
    vol = out["kline_volatility_regime_60"].round().clip(-1, 1).astype(int)
    volume_shock = (out["kline_volume_shock_regime"].abs() >= 1).astype(int)
    range_shock = (out["kline_range_shock_regime"].abs() >= 1).astype(int)
    gap_shock = (out["kline_gap_shock_regime"].abs() >= 1).astype(int)
    residual_conf = (out["score_kline_residual"].abs() >= residual_threshold).astype(int)
    out["regime_key"] = (
        "trend="
        + trend.astype(str)
        + "|vol="
        + vol.astype(str)
        + "|vshock="
        + volume_shock.astype(str)
        + "|rshock="
        + range_shock.astype(str)
        + "|gshock="
        + gap_shock.astype(str)
        + "|rconf="
        + residual_conf.astype(str)
    )
    return out


def rank_percentile_error(frame: pd.DataFrame, pred_col: str) -> float:
    data = frame[["date", "symbol", "target", pred_col]].copy()
    data = data.dropna(subset=["date", "symbol", "target", pred_col])
    if data.empty:
        return float("inf")
    true_rank = data.groupby("date")["target"].rank(pct=True, method="average")
    pred_rank = data.groupby("date")[pred_col].rank(pct=True, method="average")
    return float((true_rank - pred_rank).abs().mean())


def fit_regime_selector(
    val_source: pd.DataFrame,
    residual_confidence_quantile: float,
    min_regime_rows: int,
) -> tuple[dict[str, str], RegimeSelectorConfig, pd.DataFrame]:
    threshold = float(np.quantile(val_source["score_kline_residual"].abs(), residual_confidence_quantile))
    keyed = add_regime_key(val_source, threshold)

    global_errors = {
        source: rank_percentile_error(keyed, pred_col)
        for source, pred_col in SOURCE_COLUMNS.items()
    }
    fallback_source = min(global_errors, key=global_errors.get)

    mapping: dict[str, str] = {}
    rows: list[dict] = []
    for regime_key, group in keyed.groupby("regime_key", sort=True):
        if len(group) < min_regime_rows:
            continue
        errors = {
            source: rank_percentile_error(group, pred_col)
            for source, pred_col in SOURCE_COLUMNS.items()
        }
        selected_source = min(errors, key=errors.get)
        mapping[regime_key] = selected_source
        rows.append(
            {
                "regime_key": regime_key,
                "row_count": len(group),
                "selected_source": selected_source,
                "fallback_source": fallback_source,
                "error_return_vol_baseline": errors["return_vol_baseline"],
                "error_kline_direct": errors["kline_direct"],
                "error_kline_residual_raw": errors["kline_residual_raw"],
            }
        )

    diagnostics = pd.DataFrame(rows)
    config = RegimeSelectorConfig(
        fallback_source=fallback_source,
        residual_confidence_quantile=float(residual_confidence_quantile),
        residual_confidence_threshold=threshold,
        min_regime_rows=int(min_regime_rows),
        mapped_regime_count=len(mapping),
        val_rank_error=float(global_errors[fallback_source]),
    )
    return mapping, config, diagnostics


def fit_regime_direct_raw_blend(
    val_source: pd.DataFrame,
    blend_weights: list[float],
    residual_confidence_quantile: float,
    min_regime_rows: int,
    horizon: int,
    min_assets: int,
    long_short_fraction: float,
) -> tuple[dict[str, float], DirectRawBlendConfig, pd.DataFrame]:
    global_config = fit_direct_raw_blend(
        val_source=val_source,
        horizon=horizon,
        blend_weights=blend_weights,
        min_assets=min_assets,
        long_short_fraction=long_short_fraction,
    )
    threshold = float(np.quantile(val_source["score_kline_residual"].abs(), residual_confidence_quantile))
    keyed = add_regime_key(val_source, threshold)

    mapping: dict[str, float] = {}
    rows: list[dict] = []
    for regime_key, group in keyed.groupby("regime_key", sort=True):
        if len(group) < min_regime_rows:
            continue
        best_weight = global_config.blend_weight
        best_error = float("inf")
        for weight in blend_weights:
            candidate = group.copy()
            candidate["candidate_pred"] = direct_raw_blend_prediction(group, weight)
            error = rank_percentile_error(candidate, "candidate_pred")
            if error < best_error:
                best_error = error
                best_weight = float(weight)
        mapping[regime_key] = best_weight
        rows.append(
            {
                "regime_key": regime_key,
                "row_count": len(group),
                "selected_blend_weight": best_weight,
                "fallback_blend_weight": global_config.blend_weight,
                "rank_percentile_error": best_error,
            }
        )

    diagnostics = pd.DataFrame(rows)
    config = DirectRawBlendConfig(
        blend_weight=global_config.blend_weight,
        val_mean_rank_ic=global_config.val_mean_rank_ic,
        val_rank_ic_ir=global_config.val_rank_ic_ir,
        val_long_short_spread=global_config.val_long_short_spread,
        residual_confidence_threshold=threshold,
        mapped_regime_count=len(mapping),
    )
    return mapping, config, diagnostics


def regime_direct_raw_blend_predict(
    frame: pd.DataFrame,
    mapping: dict[str, float],
    config: DirectRawBlendConfig,
) -> tuple[np.ndarray, np.ndarray]:
    keyed = add_regime_key(frame, config.residual_confidence_threshold)
    selected_weight = keyed["regime_key"].map(mapping).fillna(config.blend_weight).to_numpy(dtype=float)
    direct = keyed["score_kline_direct"].to_numpy(dtype=float)
    raw = keyed["score_kline_residual_raw"].to_numpy(dtype=float)
    pred = (1.0 - selected_weight) * direct + selected_weight * raw
    return pred, selected_weight


def regime_selector_predict(
    frame: pd.DataFrame,
    mapping: dict[str, str],
    config: RegimeSelectorConfig,
) -> tuple[np.ndarray, np.ndarray]:
    keyed = add_regime_key(frame, config.residual_confidence_threshold)
    selected = keyed["regime_key"].map(mapping).fillna(config.fallback_source).to_numpy(dtype=object)
    pred = np.empty(len(keyed), dtype=float)
    for source, pred_col in SOURCE_COLUMNS.items():
        mask = selected == source
        pred[mask] = keyed.loc[mask, pred_col].to_numpy(dtype=float)
    return pred, selected


def make_latest_scores(
    latest_source: pd.DataFrame,
    horizon: int,
    model_name: str,
    pred: np.ndarray,
    selected_source: np.ndarray | None = None,
    selected_blend_weight: np.ndarray | None = None,
) -> pd.DataFrame:
    out = latest_source[["symbol", "as_of_date", "close", "volume"]].copy()
    out["as_of_date"] = pd.to_datetime(out["as_of_date"]).dt.date.astype(str)
    out["horizon"] = horizon
    out["model"] = f"h{horizon}_{model_name}"
    out["pred_relative_return_score"] = np.asarray(pred, dtype=float)
    out["score_return_vol_baseline"] = latest_source["score_return_vol_baseline"].to_numpy(dtype=float)
    out["score_kline_direct"] = latest_source["score_kline_direct"].to_numpy(dtype=float)
    out["score_kline_residual_raw"] = latest_source["score_kline_residual_raw"].to_numpy(dtype=float)
    out["score_kline_residual"] = latest_source["score_kline_residual"].to_numpy(dtype=float)
    out["selected_source"] = selected_source if selected_source is not None else ""
    out["selected_blend_weight"] = selected_blend_weight if selected_blend_weight is not None else np.nan
    return out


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
    regime_feature_cols = [col for col in REGIME_FEATURES if col in features.columns]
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
    regime_rows: list[pd.DataFrame] = []
    latest_rows: list[pd.DataFrame] = []
    manifest = load_manifest(Path(args.manifest))
    meta_train_end = pd.Timestamp(args.meta_train_end)

    for horizon in args.horizons:
        target_col = f"target_return_{horizon}"
        if target_col not in features.columns:
            raise SystemExit(f"Missing target column: {target_col}")
        feature_cols_needed = sorted(set(baseline_feature_cols + kline_feature_cols + regime_feature_cols))
        data = features.dropna(subset=feature_cols_needed + [target_col]).copy()
        data = data.rename(columns={target_col: "target"})
        data = add_target_end_date(data, horizon)
        data = data.dropna(subset=["target_end_date"]).copy()
        data = add_training_target(data, "target")
        train, val, train_val, test, split_stats = apply_purge_and_embargo(
            data=data,
            horizon=horizon,
            train_end=args.train_end,
            val_end=args.val_end,
            purge_label_overlap=args.purge_label_overlap,
            embargo_test_by_horizon=args.embargo_test_by_horizon,
        )
        if train.empty or val.empty or test.empty:
            raise SystemExit(f"Expected non-empty train/val/test for h={horizon}.")
        if not args.quiet:
            print(
                f"[P3] h={horizon}: train={len(train)} val={len(val)} test={len(test)} "
                f"assets={data['symbol'].nunique()}",
                flush=True,
            )
            if args.purge_label_overlap or args.embargo_test_by_horizon:
                print(
                    f"[P3] h={horizon}: purged train={split_stats['train_purged']} "
                    f"val={split_stats['val_purged']} train_val={split_stats['train_val_purged']} "
                    f"embargoed_test={split_stats['test_embargoed']}",
                    flush=True,
                )

        baseline_alpha = choose_alpha_by_rankic(
            train,
            val,
            baseline_feature_cols,
            "train_target",
            args.base_alphas,
            model_name=f"h{horizon}_baseline_val",
            horizon=horizon,
            min_assets=args.min_assets,
            long_short_fraction=args.long_short_fraction,
        )
        baseline_train_model = fit_ridge(train, baseline_feature_cols, "train_target", baseline_alpha)
        baseline_train_pred = baseline_train_model.predict(train[baseline_feature_cols])
        baseline_val_pred = baseline_train_model.predict(val[baseline_feature_cols])

        residual_train = train.copy()
        residual_train["residual_target"] = residual_train["train_target"].to_numpy(dtype=float) - baseline_train_pred
        best_residual_alpha = args.base_alphas[0]
        best_residual_score = float("-inf")
        for alpha in args.base_alphas:
            residual_model = fit_ridge(residual_train, kline_feature_cols, "residual_target", alpha)
            residual_val_pred_candidate = residual_model.predict(val[kline_feature_cols])
            combined = baseline_val_pred + residual_val_pred_candidate
            score = evaluate_prediction(
                val,
                combined,
                model_name=f"h{horizon}_residual_alpha_val",
                horizon=horizon,
                min_assets=args.min_assets,
                long_short_fraction=args.long_short_fraction,
            )["mean_rank_ic"]
            if pd.notna(score) and score > best_residual_score:
                best_residual_alpha = alpha
                best_residual_score = score
        residual_alpha = best_residual_alpha
        residual_train_model = fit_ridge(residual_train, kline_feature_cols, "residual_target", residual_alpha)
        residual_val_pred = residual_train_model.predict(val[kline_feature_cols])

        kline_alpha = choose_alpha_by_rankic(
            train,
            val,
            kline_feature_cols,
            "train_target",
            args.base_alphas,
            model_name=f"h{horizon}_kline_direct_val",
            horizon=horizon,
            min_assets=args.min_assets,
            long_short_fraction=args.long_short_fraction,
        )
        kline_train_model = fit_ridge(train, kline_feature_cols, "train_target", kline_alpha)
        kline_val_pred = kline_train_model.predict(val[kline_feature_cols])

        val_source = make_source_frame(val, baseline_val_pred, kline_val_pred, residual_val_pred)
        meta_model, meta_config, meta_cols = fit_meta_blend(
            val_source=val_source,
            horizon=horizon,
            meta_train_end=meta_train_end,
            meta_alphas=args.meta_alphas,
            blend_weights=args.blend_weights,
            min_assets=args.min_assets,
            long_short_fraction=args.long_short_fraction,
        )
        direct_raw_config = fit_direct_raw_blend(
            val_source=val_source,
            horizon=horizon,
            blend_weights=args.direct_raw_blend_weights,
            min_assets=args.min_assets,
            long_short_fraction=args.long_short_fraction,
        )
        regime_mapping, regime_config, regime_diag = fit_regime_selector(
            val_source=val_source,
            residual_confidence_quantile=args.residual_confidence_quantile,
            min_regime_rows=args.min_regime_rows,
        )
        regime_diag["horizon"] = horizon
        regime_diag["map_type"] = "source_selector"
        regime_rows.append(regime_diag)
        regime_blend_mapping, regime_blend_config, regime_blend_diag = fit_regime_direct_raw_blend(
            val_source=val_source,
            blend_weights=args.direct_raw_blend_weights,
            residual_confidence_quantile=args.residual_confidence_quantile,
            min_regime_rows=args.min_regime_rows,
            horizon=horizon,
            min_assets=args.min_assets,
            long_short_fraction=args.long_short_fraction,
        )
        regime_blend_diag["horizon"] = horizon
        regime_blend_diag["map_type"] = "direct_raw_blend"
        regime_rows.append(regime_blend_diag)

        baseline_final = fit_ridge(train_val, baseline_feature_cols, "train_target", baseline_alpha)
        baseline_train_val_pred = baseline_final.predict(train_val[baseline_feature_cols])
        residual_train_val = train_val.copy()
        residual_train_val["residual_target"] = residual_train_val["train_target"].to_numpy(dtype=float) - baseline_train_val_pred
        residual_final = fit_ridge(residual_train_val, kline_feature_cols, "residual_target", residual_alpha)
        kline_final = fit_ridge(train_val, kline_feature_cols, "train_target", kline_alpha)

        baseline_test_pred = baseline_final.predict(test[baseline_feature_cols])
        residual_test_pred = residual_final.predict(test[kline_feature_cols])
        kline_test_pred = kline_final.predict(test[kline_feature_cols])
        test_source = make_source_frame(test, baseline_test_pred, kline_test_pred, residual_test_pred)
        meta_test_pred = meta_blend_predict(test_source, meta_model, meta_cols, meta_config)
        direct_raw_test_pred = direct_raw_blend_prediction(test_source, direct_raw_config.blend_weight)
        regime_test_pred, regime_selected_source = regime_selector_predict(test_source, regime_mapping, regime_config)
        regime_blend_test_pred, regime_selected_weight = regime_direct_raw_blend_predict(
            test_source,
            regime_blend_mapping,
            regime_blend_config,
        )

        horizon_directions = [
            direction_frame(test, baseline_test_pred, f"h{horizon}_return_vol_baseline", horizon),
            direction_frame(test, kline_test_pred, f"h{horizon}_kline_direct", horizon),
            direction_frame(
                test,
                baseline_test_pred + residual_test_pred,
                f"h{horizon}_kline_residual_raw",
                horizon,
                active=np.ones(len(test), dtype=bool),
            ),
            direction_frame(test, meta_test_pred, f"h{horizon}_p3_meta_blend_ridge", horizon),
            direction_frame(test, direct_raw_test_pred, f"h{horizon}_p3_direct_raw_blend", horizon),
            direction_frame(
                test,
                regime_test_pred,
                f"h{horizon}_p3_regime_selector",
                horizon,
                active=regime_selected_source != "return_vol_baseline",
            ),
            direction_frame(
                test,
                regime_blend_test_pred,
                f"h{horizon}_p3_regime_direct_raw_blend",
                horizon,
                active=regime_selected_weight != 0.0,
            ),
        ]
        directions = pd.concat(horizon_directions, ignore_index=True)
        rankic_rows, summary = rankic_summary(directions, args.min_assets, args.long_short_fraction)
        rankic_rows["horizon"] = horizon
        summary["horizon"] = horizon
        all_directions.append(directions)
        all_rankic_rows.append(rankic_rows)
        all_summaries.append(summary)

        calibration_rows.append(
            {
                "horizon": horizon,
                "model": f"h{horizon}_p3_meta_blend_ridge",
                "baseline_alpha": baseline_alpha,
                "kline_alpha": kline_alpha,
                "residual_alpha": residual_alpha,
                "meta_alpha": meta_config.alpha,
                "blend_weight": meta_config.blend_weight,
                "anchor_source": meta_config.anchor_source,
                "val_mean_rank_ic": meta_config.val_mean_rank_ic,
                "val_rank_ic_ir": meta_config.val_rank_ic_ir,
                "val_long_short_spread": meta_config.val_long_short_spread,
                "fallback_source": "",
                "mapped_regime_count": np.nan,
                "residual_confidence_quantile": np.nan,
                "residual_confidence_threshold": np.nan,
            }
        )
        calibration_rows.append(
            {
                "horizon": horizon,
                "model": f"h{horizon}_p3_direct_raw_blend",
                "baseline_alpha": baseline_alpha,
                "kline_alpha": kline_alpha,
                "residual_alpha": residual_alpha,
                "meta_alpha": np.nan,
                "blend_weight": direct_raw_config.blend_weight,
                "anchor_source": "direct_raw",
                "val_mean_rank_ic": direct_raw_config.val_mean_rank_ic,
                "val_rank_ic_ir": direct_raw_config.val_rank_ic_ir,
                "val_long_short_spread": direct_raw_config.val_long_short_spread,
                "fallback_source": "",
                "mapped_regime_count": np.nan,
                "residual_confidence_quantile": np.nan,
                "residual_confidence_threshold": np.nan,
            }
        )
        calibration_rows.append(
            {
                "horizon": horizon,
                "model": f"h{horizon}_p3_regime_direct_raw_blend",
                "baseline_alpha": baseline_alpha,
                "kline_alpha": kline_alpha,
                "residual_alpha": residual_alpha,
                "meta_alpha": np.nan,
                "blend_weight": regime_blend_config.blend_weight,
                "anchor_source": "direct_raw",
                "val_mean_rank_ic": regime_blend_config.val_mean_rank_ic,
                "val_rank_ic_ir": regime_blend_config.val_rank_ic_ir,
                "val_long_short_spread": regime_blend_config.val_long_short_spread,
                "fallback_source": "",
                "mapped_regime_count": regime_blend_config.mapped_regime_count,
                "residual_confidence_quantile": args.residual_confidence_quantile,
                "residual_confidence_threshold": regime_blend_config.residual_confidence_threshold,
            }
        )
        calibration_rows.append(
            {
                "horizon": horizon,
                "model": f"h{horizon}_p3_regime_selector",
                "baseline_alpha": baseline_alpha,
                "kline_alpha": kline_alpha,
                "residual_alpha": residual_alpha,
                "meta_alpha": np.nan,
                "blend_weight": np.nan,
                "anchor_source": "",
                "val_mean_rank_ic": np.nan,
                "val_rank_ic_ir": np.nan,
                "val_long_short_spread": np.nan,
                "fallback_source": regime_config.fallback_source,
                "mapped_regime_count": regime_config.mapped_regime_count,
                "residual_confidence_quantile": regime_config.residual_confidence_quantile,
                "residual_confidence_threshold": regime_config.residual_confidence_threshold,
            }
        )

        if not args.quiet:
            print(
                f"[P3] h={horizon}: meta anchor={meta_config.anchor_source} "
                f"blend={meta_config.blend_weight:g} alpha={meta_config.alpha:g} "
                f"direct_raw_w={direct_raw_config.blend_weight:g} "
                f"selector fallback={regime_config.fallback_source} regimes={regime_config.mapped_regime_count}",
                flush=True,
            )

        latest = select_latest_rows(features, feature_cols_needed, as_of, args.allow_stale_days)
        latest_baseline = baseline_final.predict(latest[baseline_feature_cols])
        latest_residual = residual_final.predict(latest[kline_feature_cols])
        latest_direct = kline_final.predict(latest[kline_feature_cols])
        latest_source = make_latest_source_frame(latest, latest_baseline, latest_direct, latest_residual)
        latest_meta_pred = meta_blend_predict(latest_source, meta_model, meta_cols, meta_config)
        latest_direct_raw_pred = direct_raw_blend_prediction(latest_source, direct_raw_config.blend_weight)
        latest_regime_pred, latest_regime_source = regime_selector_predict(latest_source, regime_mapping, regime_config)
        latest_regime_blend_pred, latest_regime_blend_weight = regime_direct_raw_blend_predict(
            latest_source,
            regime_blend_mapping,
            regime_blend_config,
        )
        latest_rows.extend(
            [
                make_latest_scores(latest_source, horizon, "p3_meta_blend_ridge", latest_meta_pred),
                make_latest_scores(
                    latest_source,
                    horizon,
                    "p3_direct_raw_blend",
                    latest_direct_raw_pred,
                    selected_source=np.array(["direct_raw_blend"] * len(latest_source), dtype=object),
                    selected_blend_weight=np.full(len(latest_source), direct_raw_config.blend_weight, dtype=float),
                ),
                make_latest_scores(
                    latest_source,
                    horizon,
                    "p3_regime_selector",
                    latest_regime_pred,
                    selected_source=latest_regime_source,
                ),
                make_latest_scores(
                    latest_source,
                    horizon,
                    "p3_regime_direct_raw_blend",
                    latest_regime_blend_pred,
                    selected_source=np.array(["regime_direct_raw_blend"] * len(latest_source), dtype=object),
                    selected_blend_weight=latest_regime_blend_weight,
                ),
                make_latest_scores(
                    latest_source,
                    horizon,
                    "kline_residual_raw",
                    latest_source["score_kline_residual_raw"].to_numpy(dtype=float),
                    selected_source=np.array(["kline_residual_raw"] * len(latest_source), dtype=object),
                ),
                make_latest_scores(
                    latest_source,
                    horizon,
                    "kline_direct",
                    latest_source["score_kline_direct"].to_numpy(dtype=float),
                    selected_source=np.array(["kline_direct"] * len(latest_source), dtype=object),
                ),
            ]
        )

    directions_all = pd.concat(all_directions, ignore_index=True)
    rankic_all = pd.concat(all_rankic_rows, ignore_index=True)
    summary_all = pd.concat(all_summaries, ignore_index=True)
    calibration = pd.DataFrame(calibration_rows)
    regime_diagnostics = pd.concat(regime_rows, ignore_index=True) if regime_rows else pd.DataFrame()
    latest_scores = add_rank_scores(pd.concat(latest_rows, ignore_index=True), group_cols=["horizon", "model"])
    latest_scores = attach_manifest(latest_scores, manifest)

    prefix = args.output_prefix
    directions_path = metrics_dir / f"{prefix}_directions.csv"
    rankic_path = metrics_dir / f"{prefix}_rankic.csv"
    summary_path = metrics_dir / f"{prefix}_rankic_summary.csv"
    calibration_path = metrics_dir / f"{prefix}_calibration.csv"
    regime_path = metrics_dir / f"{prefix}_regime_map.csv"
    score_path = scores_dir / f"{prefix}_{as_of.date().isoformat()}_scores.csv"
    report_path = metrics_dir / f"{prefix}_report.md"

    directions_all.to_csv(directions_path, index=False)
    rankic_all.to_csv(rankic_path, index=False)
    summary_sorted = summary_all.sort_values(["horizon", "mean_rank_ic"], ascending=[True, False])
    summary_sorted.to_csv(summary_path, index=False)
    calibration.to_csv(calibration_path, index=False)
    regime_diagnostics.to_csv(regime_path, index=False)
    latest_scores.to_csv(score_path, index=False)

    display = summary_sorted[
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
    ]
    top_scores = latest_scores.groupby(["horizon", "model"], group_keys=False).head(args.top_k)
    report_lines = [
        "# P3 Regime-aware Reranker",
        "",
        f"data: `{args.data}`",
        f"as_of_date: `{as_of.date().isoformat()}`",
        "sources: `return_vol_baseline`, `kline_direct`, `kline_residual_raw`",
        "rerankers: `meta_blend_ridge`, `regime_selector`",
        "",
        "## Test RankIC Summary",
        "",
        safe_markdown_table(display),
        "",
        "## Calibration",
        "",
        safe_markdown_table(calibration),
        "",
        "## Latest Top Scores",
        "",
        safe_markdown_table(
            top_scores[
                [
                    col
                    for col in [
                        "horizon",
                        "model",
                        "rank",
                        "symbol",
                        "name",
                        "theme",
                        "close",
                        "pred_relative_return_score",
                        "selected_source",
                        "selected_blend_weight",
                        "percentile",
                        "signal_bucket",
                    ]
                    if col in top_scores.columns
                ]
            ]
        ),
        "",
        "Interpretation: research ranking output only, not investment advice.",
    ]
    report_path.write_text("\n".join(report_lines) + "\n", encoding="utf-8")

    print(display.to_string(index=False))
    print(f"\nSaved directions: {directions_path}")
    print(f"Saved RankIC rows: {rankic_path}")
    print(f"Saved RankIC summary: {summary_path}")
    print(f"Saved calibration: {calibration_path}")
    print(f"Saved regime map: {regime_path}")
    print(f"Saved latest scores: {score_path}")
    print(f"Saved report: {report_path}")


if __name__ == "__main__":
    main()
