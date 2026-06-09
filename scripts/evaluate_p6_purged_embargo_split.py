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
        description="P6 audit: compare plain split vs purged/embargo split for long-horizon labels."
    )
    parser.add_argument(
        "--data",
        default=str(PROJECT_ROOT / "data" / "processed" / "yfinance_personal_watchlist_daily_ohlcv_latest.csv"),
    )
    parser.add_argument("--manifest", default=str(PROJECT_ROOT / "configs" / "stock_universes.csv"))
    parser.add_argument("--universe", default="personal_watchlist_etf")
    parser.add_argument("--horizons", type=int, nargs="+", default=[20, 30, 90])
    parser.add_argument("--train-end", default="2021-12-31")
    parser.add_argument("--val-end", default="2023-12-31")
    parser.add_argument("--alphas", type=float, nargs="+", default=[0.01, 0.1, 1.0, 10.0, 100.0, 1000.0])
    parser.add_argument("--min-assets", type=int, default=5)
    parser.add_argument("--long-short-fraction", type=float, default=0.2)
    parser.add_argument("--output-prefix", default="p6_purged_embargo_split")
    parser.add_argument("--quiet", action="store_true")
    return parser.parse_args()


def add_target_end_date(features: pd.DataFrame, horizon: int) -> pd.DataFrame:
    out = features.sort_values(["symbol", "date"]).copy()
    out["target_end_date"] = out.groupby("symbol")["date"].shift(-int(horizon))
    return out


def apply_protocol(
    data: pd.DataFrame,
    horizon: int,
    protocol: str,
    train_end: str,
    val_end: str,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    train_end_ts = pd.Timestamp(train_end)
    val_end_ts = pd.Timestamp(val_end)
    train0 = data[data["split"] == "train"].copy()
    val0 = data[data["split"] == "val"].copy()
    train_val0 = data[data["split"].isin(["train", "val"])].copy()
    test0 = data[data["split"] == "test"].copy()
    train = train0.copy()
    val = val0.copy()
    train_val = train_val0.copy()
    test = test0.copy()

    stats = {
        "horizon": horizon,
        "protocol": protocol,
        "train_rows_before": len(train0),
        "val_rows_before": len(val0),
        "train_val_rows_before": len(train_val0),
        "test_rows_before": len(test0),
        "train_labels_cross_train_end": int((train0["target_end_date"] > train_end_ts).sum()),
        "val_labels_cross_val_end": int((val0["target_end_date"] > val_end_ts).sum()),
        "train_val_labels_cross_val_end": int((train_val0["target_end_date"] > val_end_ts).sum()),
        "test_embargo_dates": 0,
        "train_rows_after": len(train0),
        "val_rows_after": len(val0),
        "train_val_rows_after": len(train_val0),
        "test_rows_after": len(test0),
    }
    if protocol == "plain":
        return train, val, train_val, test, stats
    if protocol != "purged_embargo":
        raise ValueError(f"Unknown protocol: {protocol}")

    train = train[train["target_end_date"] <= train_end_ts].copy()
    val = val[val["target_end_date"] <= val_end_ts].copy()
    train_val = train_val[train_val["target_end_date"] <= val_end_ts].copy()
    test_dates = pd.Series(sorted(test["date"].dropna().unique()))
    embargo_dates = set(test_dates.iloc[: int(horizon)].tolist())
    test = test[~test["date"].isin(embargo_dates)].copy()

    stats.update(
        {
            "test_embargo_dates": len(embargo_dates),
            "train_rows_after": len(train),
            "val_rows_after": len(val),
            "train_val_rows_after": len(train_val),
            "test_rows_after": len(test),
        }
    )
    return train, val, train_val, test, stats


def select_residual_alpha(
    train: pd.DataFrame,
    val: pd.DataFrame,
    kline_cols: list[str],
    train_baseline_pred: np.ndarray,
    val_baseline_pred: np.ndarray,
    alphas: list[float],
    horizon: int,
    min_assets: int,
    long_short_fraction: float,
) -> float:
    residual_train = train.copy()
    residual_train["residual_target"] = residual_train["train_target"].to_numpy(dtype=float) - train_baseline_pred
    best_alpha = alphas[0]
    best_score = float("-inf")
    for alpha in alphas:
        model = fit_ridge(residual_train, kline_cols, "residual_target", alpha)
        residual_pred = model.predict(val[kline_cols])
        directions = direction_frame(val, val_baseline_pred + residual_pred, f"h{horizon}_residual_alpha_val", horizon)
        score = summary_score(directions, min_assets, long_short_fraction)["mean_rank_ic"]
        if pd.notna(score) and score > best_score:
            best_alpha = alpha
            best_score = score
    return best_alpha


def evaluate_protocol(
    data: pd.DataFrame,
    horizon: int,
    protocol: str,
    train_end: str,
    val_end: str,
    baseline_cols: list[str],
    kline_cols: list[str],
    alphas: list[float],
    min_assets: int,
    long_short_fraction: float,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    train, val, train_val, test, split_stats = apply_protocol(data, horizon, protocol, train_end, val_end)
    if train.empty or val.empty or train_val.empty or test.empty:
        raise ValueError(f"Empty split after protocol={protocol}, horizon={horizon}.")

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
    baseline_train_model = fit_ridge(train, baseline_cols, "train_target", baseline_alpha)
    train_baseline_pred = baseline_train_model.predict(train[baseline_cols])
    val_baseline_pred = baseline_train_model.predict(val[baseline_cols])

    residual_alpha = select_residual_alpha(
        train,
        val,
        kline_cols,
        train_baseline_pred,
        val_baseline_pred,
        alphas,
        horizon,
        min_assets,
        long_short_fraction,
    )
    kline_alpha = choose_alpha_by_rankic(
        train,
        val,
        kline_cols,
        "train_target",
        alphas,
        model_name=f"h{horizon}_{protocol}_kline_direct_val",
        horizon=horizon,
        min_assets=min_assets,
        long_short_fraction=long_short_fraction,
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
    directions = pd.concat(
        [
            direction_frame(test, test_baseline_pred, f"h{horizon}_{protocol}_return_vol_baseline", horizon),
            direction_frame(test, test_kline_pred, f"h{horizon}_{protocol}_kline_direct", horizon),
            direction_frame(
                test,
                test_baseline_pred + test_residual_pred,
                f"h{horizon}_{protocol}_raw_residual",
                horizon,
                active=np.ones(len(test), dtype=bool),
            ),
        ],
        ignore_index=True,
    )
    directions["protocol"] = protocol
    rankic_rows, summary = rankic_summary(directions, min_assets, long_short_fraction)
    rankic_rows["horizon"] = horizon
    rankic_rows["protocol"] = protocol
    summary["horizon"] = horizon
    summary["protocol"] = protocol
    split_stats.update(
        {
            "baseline_alpha": baseline_alpha,
            "kline_alpha": kline_alpha,
            "residual_alpha": residual_alpha,
        }
    )
    return directions, rankic_rows, summary, split_stats


def summarize_protocol_lift(summary: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for horizon, group in summary.groupby("horizon"):
        plain = group[group["protocol"] == "plain"].copy()
        purged = group[group["protocol"] == "purged_embargo"].copy()
        for model_suffix in ["return_vol_baseline", "kline_direct", "raw_residual"]:
            plain_row = plain[plain["model"].str.endswith(model_suffix)]
            purged_row = purged[purged["model"].str.endswith(model_suffix)]
            if plain_row.empty or purged_row.empty:
                continue
            rows.append(
                {
                    "horizon": horizon,
                    "model_suffix": model_suffix,
                    "plain_rank_ic": float(plain_row.iloc[0]["mean_rank_ic"]),
                    "purged_embargo_rank_ic": float(purged_row.iloc[0]["mean_rank_ic"]),
                    "rank_ic_change": float(purged_row.iloc[0]["mean_rank_ic"] - plain_row.iloc[0]["mean_rank_ic"]),
                    "plain_positive_rate": float(plain_row.iloc[0]["positive_rank_ic_rate"]),
                    "purged_positive_rate": float(purged_row.iloc[0]["positive_rank_ic_rate"]),
                }
            )
    return pd.DataFrame(rows)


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

    directions_all: list[pd.DataFrame] = []
    rankic_all: list[pd.DataFrame] = []
    summary_all: list[pd.DataFrame] = []
    split_rows: list[dict] = []
    feature_cols_needed = sorted(set(baseline_cols + kline_cols))
    for horizon in args.horizons:
        target_col = f"target_return_{horizon}"
        data = add_target_end_date(features, horizon)
        data = data.dropna(subset=feature_cols_needed + [target_col, "target_end_date"]).copy()
        data = data.rename(columns={target_col: "target"})
        data = add_training_target(data, "target")
        if not args.quiet:
            print(f"[P6] h={horizon}: rows={len(data)} assets={data['symbol'].nunique()}", flush=True)
        for protocol in ["plain", "purged_embargo"]:
            directions, rankic_rows, summary, split_stats = evaluate_protocol(
                data=data,
                horizon=horizon,
                protocol=protocol,
                train_end=args.train_end,
                val_end=args.val_end,
                baseline_cols=baseline_cols,
                kline_cols=kline_cols,
                alphas=args.alphas,
                min_assets=args.min_assets,
                long_short_fraction=args.long_short_fraction,
            )
            directions_all.append(directions)
            rankic_all.append(rankic_rows)
            summary_all.append(summary)
            split_rows.append(split_stats)

    directions_df = pd.concat(directions_all, ignore_index=True)
    rankic_df = pd.concat(rankic_all, ignore_index=True)
    summary_df = pd.concat(summary_all, ignore_index=True)
    split_df = pd.DataFrame(split_rows)
    lift_df = summarize_protocol_lift(summary_df)

    metrics_dir = PROJECT_ROOT / "results" / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    prefix = f"{args.output_prefix}_{args.universe}"
    directions_path = metrics_dir / f"{prefix}_directions.csv"
    rankic_path = metrics_dir / f"{prefix}_rankic.csv"
    summary_path = metrics_dir / f"{prefix}_rankic_summary.csv"
    split_path = metrics_dir / f"{prefix}_split_audit.csv"
    lift_path = metrics_dir / f"{prefix}_protocol_lift.csv"
    report_path = metrics_dir / f"{prefix}_report.md"
    directions_df.to_csv(directions_path, index=False)
    rankic_df.to_csv(rankic_path, index=False)
    summary_df.sort_values(["horizon", "protocol", "mean_rank_ic"], ascending=[True, True, False]).to_csv(
        summary_path,
        index=False,
    )
    split_df.to_csv(split_path, index=False)
    lift_df.to_csv(lift_path, index=False)

    display = summary_df[
        [
            "horizon",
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
    ].sort_values(["horizon", "protocol", "mean_rank_ic"], ascending=[True, True, False])
    split_display = split_df[
        [
            "horizon",
            "protocol",
            "train_labels_cross_train_end",
            "val_labels_cross_val_end",
            "test_embargo_dates",
            "train_rows_before",
            "train_rows_after",
            "val_rows_before",
            "val_rows_after",
            "test_rows_before",
            "test_rows_after",
        ]
    ]
    report_lines = [
        "# P6 Purged / Embargo Split Audit",
        "",
        f"data: `{args.data}`",
        f"universe: `{args.universe}`",
        f"horizons: `{', '.join(str(item) for item in args.horizons)}`",
        f"train_end: `{args.train_end}`",
        f"val_end: `{args.val_end}`",
        "",
        "## Protocol",
        "",
        "```text",
        "plain: original train/val/test split by origin date.",
        "purged_embargo: remove train labels whose target_end crosses train_end,",
        "                remove val labels whose target_end crosses val_end,",
        "                drop the first h test origin dates.",
        "```",
        "",
        "## Split Audit",
        "",
        safe_markdown_table(split_display),
        "",
        "## RankIC Summary",
        "",
        safe_markdown_table(display),
        "",
        "## Purged vs Plain Change",
        "",
        safe_markdown_table(lift_df),
        "",
        "Interpretation: purged/embargo results are stricter and should be preferred for long-horizon claims.",
        "",
        f"Saved directions: `{directions_path}`",
        f"Saved RankIC summary: `{summary_path}`",
        f"Saved split audit: `{split_path}`",
    ]
    report_path.write_text("\n".join(report_lines) + "\n", encoding="utf-8")

    print(display.to_string(index=False))
    print(f"\nSaved report: {report_path}")
    print(f"Saved summary: {summary_path}")
    print(f"Saved split audit: {split_path}")


if __name__ == "__main__":
    main()
