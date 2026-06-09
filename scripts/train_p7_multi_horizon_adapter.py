from __future__ import annotations

import argparse
import os
import sys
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
    add_training_target,
    choose_alpha_by_rankic,
    direction_frame,
    fit_ridge,
    load_manifest,
    rankic_summary,
    safe_markdown_table,
    summary_score,
)
from train_regime_gated_residual_adapter import filter_universe
from tsfm_finance.data.features import build_financial_features, finlite_feature_columns


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="P7 multi-task horizon adapter for h5/h20/h30 cross-sectional ranking."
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
    parser.add_argument("--min-assets", type=int, default=5)
    parser.add_argument("--long-short-fraction", type=float, default=0.2)
    parser.add_argument("--output-prefix", default="p7_multi_horizon_adapter")
    parser.add_argument("--quiet", action="store_true")
    return parser.parse_args()


def add_target_end_dates(features: pd.DataFrame, horizons: list[int]) -> pd.DataFrame:
    out = features.sort_values(["symbol", "date"]).copy()
    grouped = out.groupby("symbol", sort=False)
    for horizon in horizons:
        out[f"target_end_date_{horizon}"] = grouped["date"].shift(-int(horizon))
    return out


def add_cs_targets(features: pd.DataFrame, horizons: list[int]) -> pd.DataFrame:
    out = features.copy()
    for horizon in horizons:
        target_col = f"target_return_{horizon}"
        train_col = f"train_target_{horizon}"
        out[train_col] = out[target_col] - out.groupby("date")[target_col].transform("mean")
    return out


def horizon_frame(
    features: pd.DataFrame,
    horizon: int,
    feature_cols: list[str],
    protocol: str,
    train_end: str,
    val_end: str,
) -> pd.DataFrame:
    target_col = f"target_return_{horizon}"
    train_col = f"train_target_{horizon}"
    end_col = f"target_end_date_{horizon}"
    data = features.dropna(subset=feature_cols + [target_col, train_col, end_col]).copy()
    data = data.rename(columns={target_col: "target", train_col: "train_target", end_col: "target_end_date"})
    if protocol == "plain":
        return data
    if protocol != "purged_embargo":
        raise ValueError(f"unknown protocol: {protocol}")
    train_end_ts = pd.Timestamp(train_end)
    val_end_ts = pd.Timestamp(val_end)
    is_train = data["split"] == "train"
    is_val = data["split"] == "val"
    is_test = data["split"] == "test"
    keep = pd.Series(True, index=data.index)
    keep.loc[is_train] = data.loc[is_train, "target_end_date"] <= train_end_ts
    keep.loc[is_val] = data.loc[is_val, "target_end_date"] <= val_end_ts
    if is_test.any():
        test_dates = pd.Series(sorted(data.loc[is_test, "date"].dropna().unique()))
        embargo_dates = set(test_dates.iloc[: int(horizon)].tolist())
        keep.loc[is_test] = ~data.loc[is_test, "date"].isin(embargo_dates)
    return data[keep].copy()


def make_directions(
    frame: pd.DataFrame,
    pred: np.ndarray,
    model: str,
    horizon: int,
    protocol: str,
    active: np.ndarray | None = None,
) -> pd.DataFrame:
    out = direction_frame(frame, pred, model, horizon, active=active)
    out["protocol"] = protocol
    return out


def macro_val_rankic(
    frames_by_horizon: dict[int, pd.DataFrame],
    preds_by_horizon: dict[int, np.ndarray],
    model_prefix: str,
    min_assets: int,
    long_short_fraction: float,
) -> float:
    scores = []
    for horizon, frame in frames_by_horizon.items():
        directions = direction_frame(frame, preds_by_horizon[horizon], f"h{horizon}_{model_prefix}", horizon)
        score = summary_score(directions, min_assets, long_short_fraction)["mean_rank_ic"]
        if pd.notna(score):
            scores.append(float(score))
    return float(np.mean(scores)) if scores else float("nan")


def fit_single_models(
    train: pd.DataFrame,
    val: pd.DataFrame,
    train_val: pd.DataFrame,
    test: pd.DataFrame,
    feature_cols: list[str],
    alphas: list[float],
    model_name: str,
    horizon: int,
    protocol: str,
    min_assets: int,
    long_short_fraction: float,
) -> tuple[pd.DataFrame, dict]:
    alpha = choose_alpha_by_rankic(
        train,
        val,
        feature_cols,
        "train_target",
        alphas,
        model_name=f"h{horizon}_{protocol}_{model_name}_val",
        horizon=horizon,
        min_assets=min_assets,
        long_short_fraction=long_short_fraction,
    )
    model = fit_ridge(train_val, feature_cols, "train_target", alpha)
    pred = model.predict(test[feature_cols])
    directions = make_directions(test, pred, f"h{horizon}_{protocol}_{model_name}", horizon, protocol)
    return directions, {"horizon": horizon, "protocol": protocol, "model": model_name, "alpha": alpha}


def fit_raw_residual_model(
    train: pd.DataFrame,
    val: pd.DataFrame,
    train_val: pd.DataFrame,
    test: pd.DataFrame,
    baseline_cols: list[str],
    kline_cols: list[str],
    alphas: list[float],
    horizon: int,
    protocol: str,
    min_assets: int,
    long_short_fraction: float,
) -> tuple[pd.DataFrame, dict]:
    baseline_alpha = choose_alpha_by_rankic(
        train,
        val,
        baseline_cols,
        "train_target",
        alphas,
        model_name=f"h{horizon}_{protocol}_baseline_val",
        horizon=horizon,
        min_assets=min_assets,
        long_short_fraction=long_short_fraction,
    )
    baseline_train = fit_ridge(train, baseline_cols, "train_target", baseline_alpha)
    train_base_pred = baseline_train.predict(train[baseline_cols])
    val_base_pred = baseline_train.predict(val[baseline_cols])
    residual_train = train.copy()
    residual_train["residual_target"] = residual_train["train_target"].to_numpy(dtype=float) - train_base_pred
    best_alpha = alphas[0]
    best_score = float("-inf")
    for alpha in alphas:
        residual_model = fit_ridge(residual_train, kline_cols, "residual_target", alpha)
        val_pred = val_base_pred + residual_model.predict(val[kline_cols])
        directions = direction_frame(val, val_pred, f"h{horizon}_{protocol}_raw_residual_val", horizon)
        score = summary_score(directions, min_assets, long_short_fraction)["mean_rank_ic"]
        if pd.notna(score) and score > best_score:
            best_alpha = alpha
            best_score = score

    baseline_final = fit_ridge(train_val, baseline_cols, "train_target", baseline_alpha)
    train_val_base = baseline_final.predict(train_val[baseline_cols])
    residual_train_val = train_val.copy()
    residual_train_val["residual_target"] = residual_train_val["train_target"].to_numpy(dtype=float) - train_val_base
    residual_final = fit_ridge(residual_train_val, kline_cols, "residual_target", best_alpha)
    test_pred = baseline_final.predict(test[baseline_cols]) + residual_final.predict(test[kline_cols])
    directions = make_directions(
        test,
        test_pred,
        f"h{horizon}_{protocol}_single_raw_residual",
        horizon,
        protocol,
        active=np.ones(len(test), dtype=bool),
    )
    return directions, {
        "horizon": horizon,
        "protocol": protocol,
        "model": "single_raw_residual",
        "baseline_alpha": baseline_alpha,
        "residual_alpha": best_alpha,
    }


def common_multioutput_frame(
    frames: dict[int, pd.DataFrame],
    horizons: list[int],
    split: str,
    feature_cols: list[str],
) -> pd.DataFrame:
    bases = []
    for horizon in horizons:
        frame = frames[horizon]
        part = frame[frame["split"] == split][["symbol", "date", "train_target"]].copy()
        part = part.rename(columns={"train_target": f"y_{horizon}"})
        bases.append(part)
    merged = bases[0]
    for part in bases[1:]:
        merged = merged.merge(part, on=["symbol", "date"], how="inner")
    feature_source = frames[horizons[0]]
    feature_source = feature_source[feature_source["split"] == split][["symbol", "date"] + feature_cols]
    merged = merged.merge(feature_source, on=["symbol", "date"], how="left")
    return merged


def fit_multioutput_kline(
    frames: dict[int, pd.DataFrame],
    horizons: list[int],
    kline_cols: list[str],
    alphas: list[float],
    protocol: str,
    min_assets: int,
    long_short_fraction: float,
) -> tuple[pd.DataFrame, list[dict]]:
    train_common = common_multioutput_frame(frames, horizons, "train", kline_cols)
    val_common = common_multioutput_frame(frames, horizons, "val", kline_cols)
    train_val_common = pd.concat(
        [
            common_multioutput_frame(frames, horizons, "train", kline_cols),
            common_multioutput_frame(frames, horizons, "val", kline_cols),
        ],
        ignore_index=True,
    )
    y_cols = [f"y_{horizon}" for horizon in horizons]
    best_alpha = alphas[0]
    best_score = float("-inf")
    for alpha in alphas:
        model = make_pipeline(StandardScaler(), Ridge(alpha=alpha))
        model.fit(train_common[kline_cols], train_common[y_cols])
        val_pred = model.predict(val_common[kline_cols])
        preds = {
            horizon: val_pred[:, idx]
            for idx, horizon in enumerate(horizons)
        }
        val_frames = {}
        for horizon in horizons:
            val_frames[horizon] = pd.DataFrame(
                {
                    "symbol": val_common["symbol"].to_numpy(),
                    "date": val_common["date"].to_numpy(),
                    "target": val_common[f"y_{horizon}"].to_numpy(),
                    "split": "val",
                }
            )
        score = macro_val_rankic(val_frames, preds, f"{protocol}_multioutput_kline_val", min_assets, long_short_fraction)
        if pd.notna(score) and score > best_score:
            best_alpha = alpha
            best_score = score
    final = make_pipeline(StandardScaler(), Ridge(alpha=best_alpha))
    final.fit(train_val_common[kline_cols], train_val_common[y_cols])
    direction_rows = []
    for idx, horizon in enumerate(horizons):
        test = frames[horizon][frames[horizon]["split"] == "test"].copy()
        pred = final.predict(test[kline_cols])[:, idx]
        direction_rows.append(make_directions(test, pred, f"h{horizon}_{protocol}_multioutput_kline", horizon, protocol))
    return pd.concat(direction_rows, ignore_index=True), [
        {"horizon": horizon, "protocol": protocol, "model": "multioutput_kline", "alpha": best_alpha, "macro_val_rank_ic": best_score}
        for horizon in horizons
    ]


def horizon_augmented_features(frame: pd.DataFrame, base_cols: list[str], horizon: int, horizons: list[int], mode: str) -> pd.DataFrame:
    base = frame[base_cols].reset_index(drop=True).copy()
    max_h = max(horizons)
    h_norm = float(horizon) / float(max_h)
    additions: dict[str, np.ndarray | float] = {
        "horizon_norm": h_norm,
        "horizon_log_norm": float(np.log1p(horizon) / np.log1p(max_h)),
    }
    for item in horizons:
        additions[f"is_h{item}"] = 1.0 if item == horizon else 0.0
    if mode == "interaction":
        base_values = base[base_cols]
        for col in base_cols:
            values = base_values[col].to_numpy(dtype=float)
            additions[f"{col}_x_hnorm"] = values * h_norm
        for item in horizons:
            scale = 1.0 if item == horizon else 0.0
            for col in base_cols:
                additions[f"{col}_x_h{item}"] = base_values[col].to_numpy(dtype=float) * scale
    return pd.concat([base, pd.DataFrame(additions, index=base.index)], axis=1)


def stacked_frame(frames: dict[int, pd.DataFrame], horizons: list[int], base_cols: list[str], split: str, mode: str) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    parts = []
    y_parts = []
    meta_parts = []
    for horizon in horizons:
        frame = frames[horizon][frames[horizon]["split"] == split].copy()
        parts.append(horizon_augmented_features(frame, base_cols, horizon, horizons, mode))
        y_parts.append(frame["train_target"].reset_index(drop=True))
        meta = frame[["symbol", "date", "target", "split"]].reset_index(drop=True).copy()
        meta["horizon"] = horizon
        meta_parts.append(meta)
    return pd.concat(parts, ignore_index=True), pd.concat(y_parts, ignore_index=True), pd.concat(meta_parts, ignore_index=True)


def fit_horizon_adapter(
    frames: dict[int, pd.DataFrame],
    horizons: list[int],
    kline_cols: list[str],
    alphas: list[float],
    protocol: str,
    mode: str,
    min_assets: int,
    long_short_fraction: float,
) -> tuple[pd.DataFrame, list[dict]]:
    x_train, y_train, _ = stacked_frame(frames, horizons, kline_cols, "train", mode)
    x_val, _, meta_val = stacked_frame(frames, horizons, kline_cols, "val", mode)
    x_train_val = pd.concat(
        [
            stacked_frame(frames, horizons, kline_cols, "train", mode)[0],
            stacked_frame(frames, horizons, kline_cols, "val", mode)[0],
        ],
        ignore_index=True,
    )
    y_train_val = pd.concat(
        [
            stacked_frame(frames, horizons, kline_cols, "train", mode)[1],
            stacked_frame(frames, horizons, kline_cols, "val", mode)[1],
        ],
        ignore_index=True,
    )
    best_alpha = alphas[0]
    best_score = float("-inf")
    for alpha in alphas:
        model = make_pipeline(StandardScaler(), Ridge(alpha=alpha))
        model.fit(x_train, y_train)
        val_pred = model.predict(x_val)
        scores = []
        for horizon in horizons:
            mask = meta_val["horizon"] == horizon
            frame = meta_val[mask].copy().rename(columns={"date": "origin_date"})
            eval_frame = pd.DataFrame(
                {
                    "symbol": frame["symbol"].to_numpy(),
                    "date": frame["origin_date"].to_numpy(),
                    "target": frame["target"].to_numpy(),
                    "split": "val",
                }
            )
            directions = direction_frame(eval_frame, val_pred[mask.to_numpy()], f"h{horizon}_{protocol}_adapter_val", horizon)
            score = summary_score(directions, min_assets, long_short_fraction)["mean_rank_ic"]
            if pd.notna(score):
                scores.append(float(score))
        macro = float(np.mean(scores)) if scores else float("nan")
        if pd.notna(macro) and macro > best_score:
            best_alpha = alpha
            best_score = macro
    final = make_pipeline(StandardScaler(), Ridge(alpha=best_alpha))
    final.fit(x_train_val, y_train_val)
    direction_rows = []
    for horizon in horizons:
        test = frames[horizon][frames[horizon]["split"] == "test"].copy()
        x_test = horizon_augmented_features(test, kline_cols, horizon, horizons, mode)
        pred = final.predict(x_test)
        model_name = f"h{horizon}_{protocol}_p7_{mode}_adapter"
        direction_rows.append(make_directions(test, pred, model_name, horizon, protocol))
    return pd.concat(direction_rows, ignore_index=True), [
        {"horizon": horizon, "protocol": protocol, "model": f"p7_{mode}_adapter", "alpha": best_alpha, "macro_val_rank_ic": best_score}
        for horizon in horizons
    ]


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
    features = add_target_end_dates(features, horizons)
    features = add_cs_targets(features, horizons)
    baseline_cols = [column for column in RETURN_VOL_FEATURES if column in features.columns]
    kline_cols = [column for column in finlite_feature_columns() if column in features.columns]
    if not baseline_cols or not kline_cols:
        raise SystemExit("Missing baseline or K-line feature columns.")

    all_directions = []
    all_rankic = []
    all_summary = []
    config_rows = []
    split_rows = []
    for protocol in ["plain", "purged_embargo"]:
        frames = {
            horizon: horizon_frame(features, horizon, sorted(set(baseline_cols + kline_cols)), protocol, args.train_end, args.val_end)
            for horizon in horizons
        }
        for horizon, frame in frames.items():
            split_rows.append(
                {
                    "horizon": horizon,
                    "protocol": protocol,
                    "train_rows": int((frame["split"] == "train").sum()),
                    "val_rows": int((frame["split"] == "val").sum()),
                    "test_rows": int((frame["split"] == "test").sum()),
                    "test_dates": int(frame.loc[frame["split"] == "test", "date"].nunique()),
                    "assets": int(frame["symbol"].nunique()),
                }
            )
        if not args.quiet:
            print(f"[P7] protocol={protocol}", flush=True)
        for horizon in horizons:
            frame = frames[horizon]
            train = frame[frame["split"] == "train"].copy()
            val = frame[frame["split"] == "val"].copy()
            train_val = frame[frame["split"].isin(["train", "val"])].copy()
            test = frame[frame["split"] == "test"].copy()
            for name, cols in [("single_return_vol", baseline_cols), ("single_kline_direct", kline_cols)]:
                directions, config = fit_single_models(
                    train,
                    val,
                    train_val,
                    test,
                    cols,
                    args.alphas,
                    name,
                    horizon,
                    protocol,
                    args.min_assets,
                    args.long_short_fraction,
                )
                all_directions.append(directions)
                config_rows.append(config)
            directions, config = fit_raw_residual_model(
                train,
                val,
                train_val,
                test,
                baseline_cols,
                kline_cols,
                args.alphas,
                horizon,
                protocol,
                args.min_assets,
                args.long_short_fraction,
            )
            all_directions.append(directions)
            config_rows.append(config)

        directions, configs = fit_multioutput_kline(
            frames,
            horizons,
            kline_cols,
            args.alphas,
            protocol,
            args.min_assets,
            args.long_short_fraction,
        )
        all_directions.append(directions)
        config_rows.extend(configs)
        for mode in ["shared", "interaction"]:
            directions, configs = fit_horizon_adapter(
                frames,
                horizons,
                kline_cols,
                args.alphas,
                protocol,
                mode,
                args.min_assets,
                args.long_short_fraction,
            )
            all_directions.append(directions)
            config_rows.extend(configs)

        protocol_dirs = pd.concat([item for item in all_directions if item["protocol"].iloc[0] == protocol], ignore_index=True)
        rankic_rows, summary = rankic_summary(protocol_dirs, args.min_assets, args.long_short_fraction)
        rankic_rows["protocol"] = protocol
        summary["protocol"] = protocol
        all_rankic.append(rankic_rows)
        all_summary.append(summary)

    directions_df = pd.concat(all_directions, ignore_index=True)
    rankic_df = pd.concat(all_rankic, ignore_index=True)
    summary_df = pd.concat(all_summary, ignore_index=True)
    configs_df = pd.DataFrame(config_rows)
    split_df = pd.DataFrame(split_rows)

    metrics_dir = PROJECT_ROOT / "results" / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    prefix = f"{args.output_prefix}_{args.universe}"
    directions_path = metrics_dir / f"{prefix}_directions.csv"
    rankic_path = metrics_dir / f"{prefix}_rankic.csv"
    summary_path = metrics_dir / f"{prefix}_rankic_summary.csv"
    configs_path = metrics_dir / f"{prefix}_configs.csv"
    split_path = metrics_dir / f"{prefix}_split_summary.csv"
    report_path = metrics_dir / f"{prefix}_report.md"
    directions_df.to_csv(directions_path, index=False)
    rankic_df.to_csv(rankic_path, index=False)
    summary_df.sort_values(["protocol", "model"]).to_csv(summary_path, index=False)
    configs_df.to_csv(configs_path, index=False)
    split_df.to_csv(split_path, index=False)

    display = summary_df[
        [
            "protocol",
            "model",
            "window_count",
            "mean_rank_ic",
            "median_rank_ic",
            "positive_rank_ic_rate",
            "rank_ic_ir",
            "mean_long_short_spread",
            "mean_directional_accuracy",
        ]
    ].sort_values(["protocol", "mean_rank_ic"], ascending=[True, False])
    focus = display[display["protocol"] == "purged_embargo"].copy()
    report_lines = [
        "# P7 Multi-task Horizon Adapter",
        "",
        f"data: `{args.data}`",
        f"universe: `{args.universe}`",
        f"horizons: `{', '.join(str(item) for item in horizons)}`",
        "",
        "## Models",
        "",
        "| model | idea |",
        "|---|---|",
        "| single_return_vol | separate return/vol Ridge per horizon |",
        "| single_kline_direct | separate K-line Ridge per horizon |",
        "| single_raw_residual | separate return/vol + K-line residual per horizon |",
        "| multioutput_kline | one Ridge predicts h5/h20/h30 together |",
        "| p7_shared_adapter | stacked horizons with shared K-line slopes and horizon id |",
        "| p7_interaction_adapter | stacked horizons with K-line x horizon interactions |",
        "",
        "## Split Summary",
        "",
        safe_markdown_table(split_df),
        "",
        "## Purged / Embargo Focus",
        "",
        safe_markdown_table(focus),
        "",
        "## Full RankIC Summary",
        "",
        safe_markdown_table(display),
        "",
        "Interpretation: research ranking output only, not investment advice.",
        "",
        f"Saved directions: `{directions_path}`",
        f"Saved RankIC summary: `{summary_path}`",
        f"Saved configs: `{configs_path}`",
    ]
    report_path.write_text("\n".join(report_lines) + "\n", encoding="utf-8")

    print(focus.to_string(index=False))
    print(f"\nSaved report: {report_path}")
    print(f"Saved summary: {summary_path}")


if __name__ == "__main__":
    main()
