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
from sklearn.linear_model import LogisticRegression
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
    add_training_target,
    choose_alpha_by_rankic,
    direction_frame,
    fit_ridge,
    load_manifest,
    rankic_summary,
    safe_markdown_table,
    summary_score,
)
from train_regime_gated_residual_adapter import filter_universe, regime_confidence
from tsfm_finance.data.features import build_financial_features, finlite_feature_columns


GATE_REGIME_COLUMNS = [
    "kline_close_location",
    "kline_body_to_range",
    "kline_upper_shadow_to_range",
    "kline_lower_shadow_to_range",
    "kline_shadow_balance",
    "kline_reversal_pressure",
    "kline_atr_z_60",
    "kline_trend_strength_20",
    "kline_trend_regime_20",
    "kline_volatility_regime_60",
    "kline_range_shock_regime",
    "kline_volume_shock_regime",
    "kline_gap_shock_regime",
    "kline_trend_volume_alignment",
    "volume_z_20",
    "kline_return_z_20",
    "return_std_20",
    "realized_vol_20",
    "theme_market_return_mean_20",
    "theme_market_realized_vol_20",
    "theme_excess_return",
]


@dataclass(frozen=True)
class LearnedGateConfig:
    name: str
    mode: str
    scale: float
    threshold: float
    threshold_quantile: float
    power: float
    val_mean_rank_ic: float
    val_rank_ic_ir: float
    val_long_short_spread: float
    val_active_fraction: float
    val_mean_weight: float


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="P5 v2 learned soft gate: learn when K-line residual should deviate from return/vol baseline."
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
    parser.add_argument("--gate-base-fraction", type=float, default=0.65)
    parser.add_argument("--alphas", type=float, nargs="+", default=[0.01, 0.1, 1.0, 10.0, 100.0, 1000.0])
    parser.add_argument("--scales", type=float, nargs="+", default=[0.25, 0.5, 0.75, 1.0, 1.25, 1.5])
    parser.add_argument("--threshold-quantiles", type=float, nargs="+", default=[0.5, 0.6, 0.7, 0.8, 0.9])
    parser.add_argument("--powers", type=float, nargs="+", default=[1.0, 2.0])
    parser.add_argument("--min-assets", type=int, default=5)
    parser.add_argument("--long-short-fraction", type=float, default=0.2)
    parser.add_argument("--output-prefix", default="p5_learned_soft_gate_adapter")
    parser.add_argument("--quiet", action="store_true")
    return parser.parse_args()


def time_split_train(train: pd.DataFrame, base_fraction: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    dates = pd.Series(sorted(pd.to_datetime(train["date"]).dropna().unique()))
    if len(dates) < 5:
        raise ValueError("Not enough train dates for gate split.")
    cut = int(np.floor(len(dates) * base_fraction))
    cut = min(max(cut, 1), len(dates) - 1)
    base_dates = set(dates.iloc[:cut].tolist())
    base = train[train["date"].isin(base_dates)].copy()
    gate = train[~train["date"].isin(base_dates)].copy()
    if base.empty or gate.empty:
        raise ValueError("Empty base/gate split.")
    return base, gate


def gate_feature_frame(frame: pd.DataFrame, baseline_pred: np.ndarray, residual_pred: np.ndarray) -> pd.DataFrame:
    baseline_pred = np.asarray(baseline_pred, dtype=float)
    residual_pred = np.asarray(residual_pred, dtype=float)
    out = pd.DataFrame(index=frame.index)
    out["baseline_pred"] = baseline_pred
    out["abs_baseline_pred"] = np.abs(baseline_pred)
    out["residual_pred"] = residual_pred
    out["abs_residual_pred"] = np.abs(residual_pred)
    out["raw_pred"] = baseline_pred + residual_pred
    out["manual_regime_confidence"] = regime_confidence(frame, residual_pred)
    out["residual_x_confidence"] = residual_pred * out["manual_regime_confidence"].to_numpy(dtype=float)
    for column in GATE_REGIME_COLUMNS:
        if column in frame.columns:
            out[column] = pd.to_numeric(frame[column], errors="coerce")
        else:
            out[column] = 0.0
    return out.replace([np.inf, -np.inf], np.nan).fillna(0.0)


def residual_helpful_label(frame: pd.DataFrame, baseline_pred: np.ndarray, residual_pred: np.ndarray) -> np.ndarray:
    target = frame["train_target"].to_numpy(dtype=float)
    baseline_error = np.abs(target - np.asarray(baseline_pred, dtype=float))
    raw_error = np.abs(target - (np.asarray(baseline_pred, dtype=float) + np.asarray(residual_pred, dtype=float)))
    return (raw_error < baseline_error).astype(int)


def fit_gate_classifier(features: pd.DataFrame, labels: np.ndarray):
    labels = np.asarray(labels, dtype=int)
    if len(np.unique(labels)) < 2:
        return None, float(labels.mean())
    model = make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=2000, class_weight="balanced", C=1.0),
    )
    model.fit(features, labels)
    return model, float(labels.mean())


def predict_gate_probability(model, fallback_prob: float, features: pd.DataFrame) -> np.ndarray:
    if model is None:
        return np.full(len(features), fallback_prob, dtype=float)
    return model.predict_proba(features)[:, 1].astype(float)


def combine_learned_gate(
    baseline_pred: np.ndarray,
    residual_pred: np.ndarray,
    gate_prob: np.ndarray,
    config: LearnedGateConfig,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    baseline_pred = np.asarray(baseline_pred, dtype=float)
    residual_pred = np.asarray(residual_pred, dtype=float)
    gate_prob = np.asarray(gate_prob, dtype=float)
    if config.mode == "baseline":
        weights = np.zeros(len(gate_prob), dtype=float)
    elif config.mode == "raw_residual":
        weights = np.ones(len(gate_prob), dtype=float)
    elif config.mode == "learned_hard_gate":
        weights = (gate_prob >= config.threshold).astype(float)
    elif config.mode == "learned_soft_gate":
        denom = max(1.0 - config.threshold, 1e-8)
        weights = np.clip((gate_prob - config.threshold) / denom, 0.0, 1.0) ** config.power
    else:
        raise ValueError(f"Unknown learned gate mode: {config.mode}")
    active = weights > 0
    pred = baseline_pred + config.scale * residual_pred * weights
    return pred, active, weights


def score_learned_config(
    frame: pd.DataFrame,
    baseline_pred: np.ndarray,
    residual_pred: np.ndarray,
    gate_prob: np.ndarray,
    config: LearnedGateConfig,
    horizon: int,
    min_assets: int,
    long_short_fraction: float,
) -> LearnedGateConfig:
    pred, active, weights = combine_learned_gate(baseline_pred, residual_pred, gate_prob, config)
    directions = direction_frame(frame, pred, f"h{horizon}_{config.name}", horizon, active=active)
    score = summary_score(directions, min_assets, long_short_fraction)
    return LearnedGateConfig(
        name=config.name,
        mode=config.mode,
        scale=config.scale,
        threshold=config.threshold,
        threshold_quantile=config.threshold_quantile,
        power=config.power,
        val_mean_rank_ic=score["mean_rank_ic"],
        val_rank_ic_ir=score["rank_ic_ir"],
        val_long_short_spread=score["mean_long_short_spread"],
        val_active_fraction=float(active.mean()),
        val_mean_weight=float(weights.mean()),
    )


def calibrate_learned_gate(
    val: pd.DataFrame,
    horizon: int,
    baseline_pred: np.ndarray,
    residual_pred: np.ndarray,
    gate_prob: np.ndarray,
    scales: list[float],
    threshold_quantiles: list[float],
    powers: list[float],
    min_assets: int,
    long_short_fraction: float,
) -> tuple[LearnedGateConfig, list[LearnedGateConfig]]:
    candidates: list[LearnedGateConfig] = []
    base_configs = [
        LearnedGateConfig("return_vol_baseline", "baseline", 0.0, 1.0, 1.0, 1.0, np.nan, np.nan, np.nan, 0.0, 0.0),
        LearnedGateConfig("raw_residual", "raw_residual", 1.0, 0.0, 0.0, 1.0, np.nan, np.nan, np.nan, 1.0, 1.0),
    ]
    for config in base_configs:
        candidates.append(
            score_learned_config(
                val,
                baseline_pred,
                residual_pred,
                gate_prob,
                config,
                horizon,
                min_assets,
                long_short_fraction,
            )
        )
    thresholds = sorted({float(np.quantile(gate_prob, q)) for q in threshold_quantiles})
    q_by_threshold = {float(np.quantile(gate_prob, q)): float(q) for q in threshold_quantiles}
    for threshold in thresholds:
        threshold_q = q_by_threshold.get(threshold, float("nan"))
        for scale in scales:
            hard = LearnedGateConfig(
                "learned_hard_gate",
                "learned_hard_gate",
                scale,
                threshold,
                threshold_q,
                1.0,
                np.nan,
                np.nan,
                np.nan,
                0.0,
                0.0,
            )
            candidates.append(
                score_learned_config(val, baseline_pred, residual_pred, gate_prob, hard, horizon, min_assets, long_short_fraction)
            )
            for power in powers:
                soft = LearnedGateConfig(
                    "learned_soft_gate",
                    "learned_soft_gate",
                    scale,
                    threshold,
                    threshold_q,
                    power,
                    np.nan,
                    np.nan,
                    np.nan,
                    0.0,
                    0.0,
                )
                candidates.append(
                    score_learned_config(
                        val,
                        baseline_pred,
                        residual_pred,
                        gate_prob,
                        soft,
                        horizon,
                        min_assets,
                        long_short_fraction,
                    )
                )
    learned = [item for item in candidates if item.mode in {"learned_hard_gate", "learned_soft_gate"}]
    learned.sort(
        key=lambda item: (
            -np.nan_to_num(item.val_mean_rank_ic, nan=-999.0),
            -np.nan_to_num(item.val_long_short_spread, nan=-999.0),
            item.val_active_fraction,
        )
    )
    candidates.sort(
        key=lambda item: (
            -np.nan_to_num(item.val_mean_rank_ic, nan=-999.0),
            -np.nan_to_num(item.val_long_short_spread, nan=-999.0),
        )
    )
    selected = learned[0]
    selected = LearnedGateConfig(
        "selected_learned_gate",
        selected.mode,
        selected.scale,
        selected.threshold,
        selected.threshold_quantile,
        selected.power,
        selected.val_mean_rank_ic,
        selected.val_rank_ic_ir,
        selected.val_long_short_spread,
        selected.val_active_fraction,
        selected.val_mean_weight,
    )
    return selected, candidates


def config_rows(configs: list[LearnedGateConfig], horizon: int, limit: int | None = None) -> list[dict]:
    rows = []
    for config in configs[:limit]:
        rows.append(
            {
                "horizon": horizon,
                "name": config.name,
                "mode": config.mode,
                "scale": config.scale,
                "threshold": config.threshold,
                "threshold_quantile": config.threshold_quantile,
                "power": config.power,
                "val_mean_rank_ic": config.val_mean_rank_ic,
                "val_rank_ic_ir": config.val_rank_ic_ir,
                "val_long_short_spread": config.val_long_short_spread,
                "val_active_fraction": config.val_active_fraction,
                "val_mean_weight": config.val_mean_weight,
            }
        )
    return rows


def train_residual_alpha(
    train: pd.DataFrame,
    val: pd.DataFrame,
    kline_cols: list[str],
    baseline_train_pred: np.ndarray,
    baseline_val_pred: np.ndarray,
    alphas: list[float],
    horizon: int,
    min_assets: int,
    long_short_fraction: float,
) -> float:
    residual_train = train.copy()
    residual_train["residual_target"] = residual_train["train_target"].to_numpy(dtype=float) - baseline_train_pred
    best_alpha = alphas[0]
    best_score = float("-inf")
    for alpha in alphas:
        model = fit_ridge(residual_train, kline_cols, "residual_target", alpha)
        residual_pred = model.predict(val[kline_cols])
        directions = direction_frame(val, baseline_val_pred + residual_pred, f"h{horizon}_residual_alpha_val", horizon)
        score = summary_score(directions, min_assets, long_short_fraction)["mean_rank_ic"]
        if pd.notna(score) and score > best_score:
            best_alpha = alpha
            best_score = score
    return best_alpha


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
    selected_rows: list[dict] = []
    calibration_rows: list[dict] = []
    gate_diagnostics: list[dict] = []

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
        base_train, gate_train = time_split_train(train, args.gate_base_fraction)
        if not args.quiet:
            print(
                f"[P5-v2] h={horizon}: base_train={len(base_train)} gate_train={len(gate_train)} "
                f"val={len(val)} test={len(test)} assets={data['symbol'].nunique()}",
                flush=True,
            )

        gate_baseline_alpha = choose_alpha_by_rankic(
            base_train,
            gate_train,
            baseline_cols,
            "train_target",
            args.alphas,
            model_name=f"h{horizon}_gate_baseline_val",
            horizon=horizon,
            min_assets=args.min_assets,
            long_short_fraction=args.long_short_fraction,
        )
        gate_baseline_model = fit_ridge(base_train, baseline_cols, "train_target", gate_baseline_alpha)
        base_baseline_pred = gate_baseline_model.predict(base_train[baseline_cols])
        gate_baseline_pred = gate_baseline_model.predict(gate_train[baseline_cols])
        gate_residual_alpha = train_residual_alpha(
            base_train,
            gate_train,
            kline_cols,
            base_baseline_pred,
            gate_baseline_pred,
            args.alphas,
            horizon,
            args.min_assets,
            args.long_short_fraction,
        )
        gate_residual_train = base_train.copy()
        gate_residual_train["residual_target"] = gate_residual_train["train_target"].to_numpy(dtype=float) - base_baseline_pred
        gate_residual_model = fit_ridge(gate_residual_train, kline_cols, "residual_target", gate_residual_alpha)
        gate_residual_pred = gate_residual_model.predict(gate_train[kline_cols])
        gate_features = gate_feature_frame(gate_train, gate_baseline_pred, gate_residual_pred)
        gate_labels = residual_helpful_label(gate_train, gate_baseline_pred, gate_residual_pred)
        gate_model, fallback_prob = fit_gate_classifier(gate_features, gate_labels)
        gate_diagnostics.append(
            {
                "horizon": horizon,
                "gate_train_rows": len(gate_train),
                "gate_positive_rate": float(gate_labels.mean()),
                "gate_baseline_alpha": gate_baseline_alpha,
                "gate_residual_alpha": gate_residual_alpha,
                "gate_model_fallback_prob": fallback_prob,
            }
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
        residual_alpha = train_residual_alpha(
            train,
            val,
            kline_cols,
            train_baseline_pred,
            val_baseline_pred,
            args.alphas,
            horizon,
            args.min_assets,
            args.long_short_fraction,
        )
        residual_train = train.copy()
        residual_train["residual_target"] = residual_train["train_target"].to_numpy(dtype=float) - train_baseline_pred
        residual_train_model = fit_ridge(residual_train, kline_cols, "residual_target", residual_alpha)
        val_residual_pred = residual_train_model.predict(val[kline_cols])
        val_gate_features = gate_feature_frame(val, val_baseline_pred, val_residual_pred)
        val_gate_prob = predict_gate_probability(gate_model, fallback_prob, val_gate_features)

        selected, candidates = calibrate_learned_gate(
            val,
            horizon,
            val_baseline_pred,
            val_residual_pred,
            val_gate_prob,
            args.scales,
            args.threshold_quantiles,
            args.powers,
            args.min_assets,
            args.long_short_fraction,
        )
        selected_rows.extend(config_rows([selected], horizon=horizon))
        calibration_rows.extend(config_rows(candidates, horizon=horizon, limit=40))
        if not args.quiet:
            print(
                f"[P5-v2] h={horizon}: selected {selected.mode} "
                f"scale={selected.scale:g} q={selected.threshold_quantile:g} "
                f"val_rank_ic={selected.val_mean_rank_ic:.6f} active={selected.val_active_fraction:.3f}",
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
        residual_final = fit_ridge(residual_train_val, kline_cols, "residual_target", residual_alpha)
        kline_final = fit_ridge(train_val, kline_cols, "train_target", kline_alpha)

        test_baseline_pred = baseline_final.predict(test[baseline_cols])
        test_residual_pred = residual_final.predict(test[kline_cols])
        test_kline_pred = kline_final.predict(test[kline_cols])
        test_gate_features = gate_feature_frame(test, test_baseline_pred, test_residual_pred)
        test_gate_prob = predict_gate_probability(gate_model, fallback_prob, test_gate_features)
        selected_pred, selected_active, selected_weights = combine_learned_gate(
            test_baseline_pred,
            test_residual_pred,
            test_gate_prob,
            selected,
        )
        raw_pred = test_baseline_pred + test_residual_pred
        test_dirs = pd.concat(
            [
                direction_frame(test, test_baseline_pred, f"h{horizon}_return_vol_baseline", horizon),
                direction_frame(test, test_kline_pred, f"h{horizon}_kline_direct", horizon),
                direction_frame(test, raw_pred, f"h{horizon}_raw_residual", horizon, active=np.ones(len(test), dtype=bool)),
                direction_frame(test, selected_pred, f"h{horizon}_selected_learned_gate", horizon, active=selected_active),
            ],
            ignore_index=True,
        )
        test_dirs["gate_weight"] = np.nan
        selected_mask = test_dirs["model"] == f"h{horizon}_selected_learned_gate"
        test_dirs.loc[selected_mask, "gate_weight"] = selected_weights
        test_dirs.loc[selected_mask, "gate_prob"] = test_gate_prob
        rankic_rows, summary = rankic_summary(test_dirs, args.min_assets, args.long_short_fraction)
        rankic_rows["horizon"] = horizon
        summary["horizon"] = horizon
        all_directions.append(test_dirs)
        all_rankic_rows.append(rankic_rows)
        all_summaries.append(summary)

    directions_all = pd.concat(all_directions, ignore_index=True)
    rankic_all = pd.concat(all_rankic_rows, ignore_index=True)
    summary_all = pd.concat(all_summaries, ignore_index=True)
    selected_frame = pd.DataFrame(selected_rows)
    calibration = pd.DataFrame(calibration_rows)
    diagnostics = pd.DataFrame(gate_diagnostics)

    prefix = f"{args.output_prefix}_{args.universe}"
    directions_path = metrics_dir / f"{prefix}_directions.csv"
    rankic_path = metrics_dir / f"{prefix}_rankic.csv"
    summary_path = metrics_dir / f"{prefix}_rankic_summary.csv"
    selected_path = metrics_dir / f"{prefix}_selected_config.csv"
    calibration_path = metrics_dir / f"{prefix}_calibration_top40.csv"
    diagnostics_path = metrics_dir / f"{prefix}_gate_diagnostics.csv"
    report_path = metrics_dir / f"{prefix}_report.md"
    directions_all.to_csv(directions_path, index=False)
    rankic_all.to_csv(rankic_path, index=False)
    summary_all.sort_values(["horizon", "mean_rank_ic"], ascending=[True, False]).to_csv(summary_path, index=False)
    selected_frame.to_csv(selected_path, index=False)
    calibration.to_csv(calibration_path, index=False)
    diagnostics.to_csv(diagnostics_path, index=False)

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
        "# P5 v2 Learned Soft Gate Adapter",
        "",
        f"data: `{args.data}`",
        f"universe: `{args.universe}`",
        f"horizons: `{', '.join(str(item) for item in args.horizons)}`",
        "",
        "## Method",
        "",
        "```text",
        "1. Fit return/vol Ridge baseline.",
        "2. Fit K-line residual Ridge on target - baseline.",
        "3. Use an early/later train split to create out-of-sample residual-helpful labels.",
        "4. Train a logistic gate on residual strength and K-line regime features.",
        "5. Calibrate hard/soft high-confidence gates on validation RankIC.",
        "```",
        "",
        "## Gate Diagnostics",
        "",
        safe_markdown_table(diagnostics),
        "",
        "## Selected Learned Gate",
        "",
        safe_markdown_table(selected_frame),
        "",
        "## Test RankIC Summary",
        "",
        safe_markdown_table(display),
        "",
        "## Top Validation Candidates",
        "",
        safe_markdown_table(calibration.head(30)),
        "",
        "Interpretation: research ranking output only, not investment advice.",
        "",
        f"Saved directions: `{directions_path}`",
        f"Saved RankIC summary: `{summary_path}`",
        f"Saved selected config: `{selected_path}`",
    ]
    report_path.write_text("\n".join(report_lines) + "\n", encoding="utf-8")

    print(display.to_string(index=False))
    print(f"\nSaved report: {report_path}")
    print(f"Saved summary: {summary_path}")
    print(f"Saved selected config: {selected_path}")


if __name__ == "__main__":
    main()
