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

SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))
SCRIPT_ROOT = PROJECT_ROOT / "scripts"
if str(SCRIPT_ROOT) not in sys.path:
    sys.path.insert(0, str(SCRIPT_ROOT))

from train_mid_horizon_residual_adaptation import (
    RETURN_VOL_FEATURES,
    add_training_target,
    choose_alpha_by_rankic,
    direction_frame,
    fit_ridge,
    load_manifest,
    rankic_summary,
    safe_markdown_table,
    summary_score,
)
from tsfm_finance.data.features import build_financial_features, finlite_feature_columns


@dataclass(frozen=True)
class GateConfig:
    name: str
    mode: str
    scale: float
    residual_quantile: float
    regime_quantile: float
    residual_threshold: float
    regime_threshold: float
    val_mean_rank_ic: float
    val_rank_ic_ir: float
    val_long_short_spread: float
    val_active_fraction: float
    fallback_to_baseline: bool = False


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="P5 regime-gated residual adapter: use K-line residual only in high-confidence regimes."
    )
    parser.add_argument(
        "--data",
        default=str(PROJECT_ROOT / "data" / "processed" / "yfinance_personal_watchlist_daily_ohlcv_latest.csv"),
    )
    parser.add_argument("--manifest", default=str(PROJECT_ROOT / "configs" / "stock_universes.csv"))
    parser.add_argument("--universe", default="personal_watchlist_etf")
    parser.add_argument("--horizons", type=int, nargs="+", default=[20])
    parser.add_argument("--train-end", default="2021-12-31")
    parser.add_argument("--val-end", default="2023-12-31")
    parser.add_argument("--alphas", type=float, nargs="+", default=[0.01, 0.1, 1.0, 10.0, 100.0, 1000.0])
    parser.add_argument("--scales", type=float, nargs="+", default=[0.25, 0.5, 0.75, 1.0, 1.25])
    parser.add_argument("--residual-quantiles", type=float, nargs="+", default=[0.5, 0.7, 0.8, 0.9])
    parser.add_argument("--regime-quantiles", type=float, nargs="+", default=[0.5, 0.7, 0.8, 0.9])
    parser.add_argument("--min-val-lift", type=float, default=0.0)
    parser.add_argument("--min-assets", type=int, default=5)
    parser.add_argument("--long-short-fraction", type=float, default=0.2)
    parser.add_argument("--output-prefix", default="p5_regime_gated_residual_adapter")
    parser.add_argument("--quiet", action="store_true")
    return parser.parse_args()


def filter_universe(raw: pd.DataFrame, manifest: pd.DataFrame, universe: str) -> pd.DataFrame:
    if universe in {"all", "*"}:
        return raw.copy()
    if manifest.empty or "baskets" not in manifest.columns:
        raise ValueError("Manifest with a baskets column is required for universe filtering.")
    selected = manifest[
        manifest["baskets"].fillna("").astype(str).str.split(";").apply(lambda items: universe in set(items))
    ]["symbol"].astype(str)
    if selected.empty:
        raise ValueError(f"No symbols found for universe={universe!r}.")
    return raw[raw["symbol"].astype(str).isin(set(selected))].copy()


def clipped_abs(frame: pd.DataFrame, column: str, clip: float = 5.0) -> pd.Series:
    if column not in frame.columns:
        return pd.Series(0.0, index=frame.index)
    values = pd.to_numeric(frame[column], errors="coerce").fillna(0.0).abs()
    return values.clip(upper=clip)


def regime_confidence(frame: pd.DataFrame, residual_pred: np.ndarray) -> np.ndarray:
    trend = clipped_abs(frame, "kline_trend_strength_20", clip=5.0)
    atr = clipped_abs(frame, "kline_atr_z_60", clip=5.0)
    volume = clipped_abs(frame, "volume_z_20", clip=5.0)
    range_shock = clipped_abs(frame, "kline_range_z_20", clip=5.0)
    gap = clipped_abs(frame, "kline_gap_shock_regime", clip=2.0)
    alignment = clipped_abs(frame, "kline_trend_volume_alignment", clip=5.0)
    base = (
        0.25 * trend
        + 0.20 * atr
        + 0.20 * volume
        + 0.15 * range_shock
        + 0.10 * gap
        + 0.10 * alignment
    )
    trend_proxy = (
        pd.to_numeric(frame.get("kline_trend_strength_20", 0.0), errors="coerce").fillna(0.0)
        + 0.5 * pd.to_numeric(frame.get("kline_trend_volume_alignment", 0.0), errors="coerce").fillna(0.0)
        + 0.5 * pd.to_numeric(frame.get("theme_excess_return", 0.0), errors="coerce").fillna(0.0)
    )
    coherence = np.where(np.asarray(residual_pred) * trend_proxy.to_numpy(dtype=float) >= 0, 1.0, 0.55)
    return base.to_numpy(dtype=float) * coherence


def combine_prediction(
    baseline_pred: np.ndarray,
    residual_pred: np.ndarray,
    confidence: np.ndarray,
    config: GateConfig,
) -> tuple[np.ndarray, np.ndarray]:
    baseline_pred = np.asarray(baseline_pred, dtype=float)
    residual_pred = np.asarray(residual_pred, dtype=float)
    confidence = np.asarray(confidence, dtype=float)
    if config.fallback_to_baseline or config.mode == "baseline":
        return baseline_pred.copy(), np.zeros(len(baseline_pred), dtype=bool)
    if config.mode == "raw_residual":
        active = np.ones(len(baseline_pred), dtype=bool)
    elif config.mode == "residual_abs_gate":
        active = np.abs(residual_pred) >= config.residual_threshold
    elif config.mode == "regime_gate":
        active = confidence >= config.regime_threshold
    elif config.mode == "hybrid_gate":
        active = (np.abs(residual_pred) >= config.residual_threshold) & (confidence >= config.regime_threshold)
    else:
        raise ValueError(f"Unknown gate mode: {config.mode}")
    pred = baseline_pred.copy()
    pred[active] = pred[active] + config.scale * residual_pred[active]
    return pred, active


def score_config(
    frame: pd.DataFrame,
    baseline_pred: np.ndarray,
    residual_pred: np.ndarray,
    confidence: np.ndarray,
    config: GateConfig,
    horizon: int,
    min_assets: int,
    long_short_fraction: float,
) -> GateConfig:
    pred, active = combine_prediction(baseline_pred, residual_pred, confidence, config)
    directions = direction_frame(frame, pred, f"h{horizon}_{config.name}", horizon, active=active)
    score = summary_score(directions, min_assets, long_short_fraction)
    return GateConfig(
        name=config.name,
        mode=config.mode,
        scale=config.scale,
        residual_quantile=config.residual_quantile,
        regime_quantile=config.regime_quantile,
        residual_threshold=config.residual_threshold,
        regime_threshold=config.regime_threshold,
        val_mean_rank_ic=score["mean_rank_ic"],
        val_rank_ic_ir=score["rank_ic_ir"],
        val_long_short_spread=score["mean_long_short_spread"],
        val_active_fraction=float(active.mean()),
        fallback_to_baseline=config.fallback_to_baseline,
    )


def calibrate_gates(
    val: pd.DataFrame,
    horizon: int,
    baseline_pred: np.ndarray,
    residual_pred: np.ndarray,
    confidence: np.ndarray,
    scales: list[float],
    residual_quantiles: list[float],
    regime_quantiles: list[float],
    min_val_lift: float,
    min_assets: int,
    long_short_fraction: float,
) -> tuple[GateConfig, list[GateConfig]]:
    baseline_config = GateConfig(
        name="return_vol_baseline",
        mode="baseline",
        scale=0.0,
        residual_quantile=0.0,
        regime_quantile=0.0,
        residual_threshold=0.0,
        regime_threshold=0.0,
        val_mean_rank_ic=float("nan"),
        val_rank_ic_ir=float("nan"),
        val_long_short_spread=float("nan"),
        val_active_fraction=0.0,
        fallback_to_baseline=True,
    )
    baseline_scored = score_config(
        val,
        baseline_pred,
        residual_pred,
        confidence,
        baseline_config,
        horizon,
        min_assets,
        long_short_fraction,
    )
    candidates = [baseline_scored]
    abs_resid = np.abs(np.asarray(residual_pred, dtype=float))
    for scale in scales:
        raw = GateConfig(
            name="raw_residual",
            mode="raw_residual",
            scale=scale,
            residual_quantile=0.0,
            regime_quantile=0.0,
            residual_threshold=0.0,
            regime_threshold=0.0,
            val_mean_rank_ic=float("nan"),
            val_rank_ic_ir=float("nan"),
            val_long_short_spread=float("nan"),
            val_active_fraction=1.0,
        )
        candidates.append(
            score_config(val, baseline_pred, residual_pred, confidence, raw, horizon, min_assets, long_short_fraction)
        )
    for residual_q in residual_quantiles:
        residual_threshold = float(np.quantile(abs_resid, residual_q))
        for scale in scales:
            cfg = GateConfig(
                name="residual_abs_gate",
                mode="residual_abs_gate",
                scale=scale,
                residual_quantile=float(residual_q),
                regime_quantile=0.0,
                residual_threshold=residual_threshold,
                regime_threshold=0.0,
                val_mean_rank_ic=float("nan"),
                val_rank_ic_ir=float("nan"),
                val_long_short_spread=float("nan"),
                val_active_fraction=0.0,
            )
            candidates.append(
                score_config(val, baseline_pred, residual_pred, confidence, cfg, horizon, min_assets, long_short_fraction)
            )
    for regime_q in regime_quantiles:
        regime_threshold = float(np.quantile(confidence, regime_q))
        for scale in scales:
            cfg = GateConfig(
                name="regime_gate",
                mode="regime_gate",
                scale=scale,
                residual_quantile=0.0,
                regime_quantile=float(regime_q),
                residual_threshold=0.0,
                regime_threshold=regime_threshold,
                val_mean_rank_ic=float("nan"),
                val_rank_ic_ir=float("nan"),
                val_long_short_spread=float("nan"),
                val_active_fraction=0.0,
            )
            candidates.append(
                score_config(val, baseline_pred, residual_pred, confidence, cfg, horizon, min_assets, long_short_fraction)
            )
    for residual_q in residual_quantiles:
        residual_threshold = float(np.quantile(abs_resid, residual_q))
        for regime_q in regime_quantiles:
            regime_threshold = float(np.quantile(confidence, regime_q))
            for scale in scales:
                cfg = GateConfig(
                    name="hybrid_gate",
                    mode="hybrid_gate",
                    scale=scale,
                    residual_quantile=float(residual_q),
                    regime_quantile=float(regime_q),
                    residual_threshold=residual_threshold,
                    regime_threshold=regime_threshold,
                    val_mean_rank_ic=float("nan"),
                    val_rank_ic_ir=float("nan"),
                    val_long_short_spread=float("nan"),
                    val_active_fraction=0.0,
                )
                candidates.append(
                    score_config(val, baseline_pred, residual_pred, confidence, cfg, horizon, min_assets, long_short_fraction)
                )
    candidates.sort(
        key=lambda item: (
            -np.nan_to_num(item.val_mean_rank_ic, nan=-999.0),
            -np.nan_to_num(item.val_long_short_spread, nan=-999.0),
            abs(item.val_active_fraction - 0.25),
        )
    )
    best = candidates[0]
    if best.val_mean_rank_ic < baseline_scored.val_mean_rank_ic + min_val_lift:
        best = GateConfig(
            name="selected_or_baseline",
            mode="baseline",
            scale=0.0,
            residual_quantile=best.residual_quantile,
            regime_quantile=best.regime_quantile,
            residual_threshold=best.residual_threshold,
            regime_threshold=best.regime_threshold,
            val_mean_rank_ic=baseline_scored.val_mean_rank_ic,
            val_rank_ic_ir=baseline_scored.val_rank_ic_ir,
            val_long_short_spread=baseline_scored.val_long_short_spread,
            val_active_fraction=0.0,
            fallback_to_baseline=True,
        )
    else:
        best = GateConfig(
            name="selected_regime_gated_residual",
            mode=best.mode,
            scale=best.scale,
            residual_quantile=best.residual_quantile,
            regime_quantile=best.regime_quantile,
            residual_threshold=best.residual_threshold,
            regime_threshold=best.regime_threshold,
            val_mean_rank_ic=best.val_mean_rank_ic,
            val_rank_ic_ir=best.val_rank_ic_ir,
            val_long_short_spread=best.val_long_short_spread,
            val_active_fraction=best.val_active_fraction,
            fallback_to_baseline=False,
        )
    return best, candidates


def asdict_rows(configs: list[GateConfig], horizon: int, limit: int | None = None) -> list[dict]:
    rows = []
    for config in configs[:limit]:
        rows.append(
            {
                "horizon": horizon,
                "name": config.name,
                "mode": config.mode,
                "scale": config.scale,
                "residual_quantile": config.residual_quantile,
                "regime_quantile": config.regime_quantile,
                "residual_threshold": config.residual_threshold,
                "regime_threshold": config.regime_threshold,
                "val_mean_rank_ic": config.val_mean_rank_ic,
                "val_rank_ic_ir": config.val_rank_ic_ir,
                "val_long_short_spread": config.val_long_short_spread,
                "val_active_fraction": config.val_active_fraction,
                "fallback_to_baseline": config.fallback_to_baseline,
            }
        )
    return rows


def rename_config(config: GateConfig, name: str) -> GateConfig:
    return GateConfig(
        name=name,
        mode=config.mode,
        scale=config.scale,
        residual_quantile=config.residual_quantile,
        regime_quantile=config.regime_quantile,
        residual_threshold=config.residual_threshold,
        regime_threshold=config.regime_threshold,
        val_mean_rank_ic=config.val_mean_rank_ic,
        val_rank_ic_ir=config.val_rank_ic_ir,
        val_long_short_spread=config.val_long_short_spread,
        val_active_fraction=config.val_active_fraction,
        fallback_to_baseline=config.fallback_to_baseline,
    )


def main() -> None:
    args = parse_args()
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
        horizons=args.horizons,
        market_symbols=sorted(raw["symbol"].unique()),
        train_end=args.train_end,
        val_end=args.val_end,
    )
    baseline_cols = [column for column in RETURN_VOL_FEATURES if column in features.columns]
    kline_cols = [column for column in finlite_feature_columns() if column in features.columns]
    if not baseline_cols or not kline_cols:
        raise SystemExit("Missing baseline or K-line feature columns.")

    metrics_dir = PROJECT_ROOT / "results" / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    all_directions: list[pd.DataFrame] = []
    all_rankic_rows: list[pd.DataFrame] = []
    all_summaries: list[pd.DataFrame] = []
    calibration_rows: list[dict] = []
    selected_rows: list[dict] = []

    for horizon in args.horizons:
        target_col = f"target_return_{horizon}"
        feature_cols_needed = sorted(set(baseline_cols + kline_cols))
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
                f"[P5] h={horizon}: universe={args.universe} train={len(train)} "
                f"val={len(val)} test={len(test)} assets={data['symbol'].nunique()}",
                flush=True,
            )

        baseline_alpha = choose_alpha_by_rankic(
            train,
            val,
            baseline_cols,
            "train_target",
            args.alphas,
            model_name=f"h{horizon}_baseline_val",
            horizon=horizon,
            min_assets=args.min_assets,
            long_short_fraction=args.long_short_fraction,
        )
        baseline_train_model = fit_ridge(train, baseline_cols, "train_target", baseline_alpha)
        train_baseline_pred = baseline_train_model.predict(train[baseline_cols])
        val_baseline_pred = baseline_train_model.predict(val[baseline_cols])

        residual_train = train.copy()
        residual_train["residual_target"] = residual_train["train_target"].to_numpy(dtype=float) - train_baseline_pred
        best_residual_alpha = args.alphas[0]
        best_residual_score = float("-inf")
        for alpha in args.alphas:
            residual_model = fit_ridge(residual_train, kline_cols, "residual_target", alpha)
            val_residual_pred = residual_model.predict(val[kline_cols])
            val_dir = direction_frame(val, val_baseline_pred + val_residual_pred, f"h{horizon}_residual_alpha_val", horizon)
            score = summary_score(val_dir, args.min_assets, args.long_short_fraction)["mean_rank_ic"]
            if pd.notna(score) and score > best_residual_score:
                best_residual_alpha = alpha
                best_residual_score = score
        residual_train_model = fit_ridge(residual_train, kline_cols, "residual_target", best_residual_alpha)
        val_residual_pred = residual_train_model.predict(val[kline_cols])
        val_confidence = regime_confidence(val, val_residual_pred)

        selected, candidates = calibrate_gates(
            val=val,
            horizon=horizon,
            baseline_pred=val_baseline_pred,
            residual_pred=val_residual_pred,
            confidence=val_confidence,
            scales=args.scales,
            residual_quantiles=args.residual_quantiles,
            regime_quantiles=args.regime_quantiles,
            min_val_lift=args.min_val_lift,
            min_assets=args.min_assets,
            long_short_fraction=args.long_short_fraction,
        )
        gated_candidates = [config for config in candidates if config.mode in {"residual_abs_gate", "regime_gate", "hybrid_gate"}]
        forced_gate = rename_config(gated_candidates[0], "forced_best_gate") if gated_candidates else selected
        selected_rows.extend(asdict_rows([selected, forced_gate], horizon=horizon))
        calibration_rows.extend(asdict_rows(candidates, horizon=horizon, limit=30))
        if not args.quiet:
            print(
                f"[P5] h={horizon}: selected mode={selected.mode} scale={selected.scale:g} "
                f"res_q={selected.residual_quantile:g} regime_q={selected.regime_quantile:g} "
                f"val_rank_ic={selected.val_mean_rank_ic:.6f}",
                flush=True,
            )

        kline_alpha = choose_alpha_by_rankic(
            train,
            val,
            kline_cols,
            "train_target",
            args.alphas,
            model_name=f"h{horizon}_kline_direct_val",
            horizon=horizon,
            min_assets=args.min_assets,
            long_short_fraction=args.long_short_fraction,
        )
        baseline_final = fit_ridge(train_val, baseline_cols, "train_target", baseline_alpha)
        train_val_baseline_pred = baseline_final.predict(train_val[baseline_cols])
        residual_train_val = train_val.copy()
        residual_train_val["residual_target"] = residual_train_val["train_target"].to_numpy(dtype=float) - train_val_baseline_pred
        residual_final = fit_ridge(residual_train_val, kline_cols, "residual_target", best_residual_alpha)
        kline_final = fit_ridge(train_val, kline_cols, "train_target", kline_alpha)

        test_baseline_pred = baseline_final.predict(test[baseline_cols])
        test_residual_pred = residual_final.predict(test[kline_cols])
        test_kline_pred = kline_final.predict(test[kline_cols])
        test_confidence = regime_confidence(test, test_residual_pred)
        selected_pred, selected_active = combine_prediction(test_baseline_pred, test_residual_pred, test_confidence, selected)
        forced_gate_pred, forced_gate_active = combine_prediction(
            test_baseline_pred,
            test_residual_pred,
            test_confidence,
            forced_gate,
        )
        raw_pred = test_baseline_pred + test_residual_pred

        horizon_directions = pd.concat(
            [
                direction_frame(test, test_baseline_pred, f"h{horizon}_return_vol_baseline", horizon),
                direction_frame(test, test_kline_pred, f"h{horizon}_kline_direct", horizon),
                direction_frame(
                    test,
                    raw_pred,
                    f"h{horizon}_raw_residual",
                    horizon,
                    active=np.ones(len(test), dtype=bool),
                ),
                direction_frame(
                    test,
                    selected_pred,
                    f"h{horizon}_selected_regime_gated_residual",
                    horizon,
                    active=selected_active,
                ),
                direction_frame(
                    test,
                    forced_gate_pred,
                    f"h{horizon}_forced_best_gate",
                    horizon,
                    active=forced_gate_active,
                ),
            ],
            ignore_index=True,
        )
        rankic_rows, summary = rankic_summary(horizon_directions, args.min_assets, args.long_short_fraction)
        rankic_rows["horizon"] = horizon
        summary["horizon"] = horizon
        all_directions.append(horizon_directions)
        all_rankic_rows.append(rankic_rows)
        all_summaries.append(summary)

    directions_all = pd.concat(all_directions, ignore_index=True)
    rankic_all = pd.concat(all_rankic_rows, ignore_index=True)
    summary_all = pd.concat(all_summaries, ignore_index=True)
    calibration = pd.DataFrame(calibration_rows)
    selected_frame = pd.DataFrame(selected_rows)

    prefix = f"{args.output_prefix}_{args.universe}"
    directions_path = metrics_dir / f"{prefix}_directions.csv"
    rankic_path = metrics_dir / f"{prefix}_rankic.csv"
    summary_path = metrics_dir / f"{prefix}_rankic_summary.csv"
    calibration_path = metrics_dir / f"{prefix}_calibration_top30.csv"
    selected_path = metrics_dir / f"{prefix}_selected_config.csv"
    report_path = metrics_dir / f"{prefix}_report.md"
    directions_all.to_csv(directions_path, index=False)
    rankic_all.to_csv(rankic_path, index=False)
    summary_all.sort_values(["horizon", "mean_rank_ic"], ascending=[True, False]).to_csv(summary_path, index=False)
    calibration.to_csv(calibration_path, index=False)
    selected_frame.to_csv(selected_path, index=False)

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
    report_lines = [
        "# P5 Regime-gated Residual Adapter",
        "",
        f"data: `{args.data}`",
        f"universe: `{args.universe}`",
        f"horizons: `{', '.join(str(item) for item in args.horizons)}`",
        "",
        "## Method",
        "",
        "```text",
        "return/vol Ridge baseline",
        "+ K-line Ridge residual",
        "+ regime confidence gate based on trend, volatility, volume, range, gap, and trend-volume alignment",
        "=> only high-confidence K-line regimes are allowed to move away from the baseline",
        "```",
        "",
        "## Selected Config",
        "",
        safe_markdown_table(selected_frame),
        "",
        "## Test RankIC Summary",
        "",
        safe_markdown_table(display),
        "",
        "## Top Validation Gate Candidates",
        "",
        safe_markdown_table(calibration.head(20)),
        "",
        "Interpretation: research ranking output only, not investment advice.",
        "",
        f"Saved directions: `{directions_path}`",
        f"Saved RankIC rows: `{rankic_path}`",
        f"Saved RankIC summary: `{summary_path}`",
        f"Saved calibration: `{calibration_path}`",
    ]
    report_path.write_text("\n".join(report_lines) + "\n", encoding="utf-8")

    print(display.to_string(index=False))
    print(f"\nSaved report: {report_path}")
    print(f"Saved summary: {summary_path}")
    print(f"Saved selected config: {selected_path}")


if __name__ == "__main__":
    main()
