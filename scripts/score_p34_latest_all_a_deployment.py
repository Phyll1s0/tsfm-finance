from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(PROJECT_ROOT / ".cache" / "matplotlib"))

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge

SRC_ROOT = PROJECT_ROOT / "src"
SCRIPTS_ROOT = PROJECT_ROOT / "scripts"
for root in [SRC_ROOT, SCRIPTS_ROOT]:
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))

from tsfm_finance.data.features import build_financial_features, finlite_feature_columns

from evaluate_p30_all_a_scale_effect import (  # noqa: E402
    add_training_target,
    cap_rows,
    load_selected_ohlcv,
    manifest_metadata,
    parse_sample_size,
    summarize_availability,
)
from train_p33_board_neutral_moe import infer_board_group  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="P34 latest all-A research scoring with the P33 cost-aware selected model family."
    )
    parser.add_argument(
        "--data",
        default=str(PROJECT_ROOT / "data" / "processed" / "baostock_all_a_daily_ohlcv.csv"),
    )
    parser.add_argument(
        "--manifest",
        default=str(PROJECT_ROOT / "configs" / "baostock_all_a_universe.csv"),
    )
    parser.add_argument(
        "--selector",
        default=str(PROJECT_ROOT / "results" / "metrics" / "p33_cost_aware_board_selector_selection.csv"),
    )
    parser.add_argument("--sample-size", default="3000")
    parser.add_argument("--horizons", type=int, nargs="+", default=[5, 20, 30])
    parser.add_argument("--weights", type=float, nargs="+", default=[0.15, 0.55, 0.30])
    parser.add_argument("--start-date", default="2016-01-01")
    parser.add_argument("--min-history-days", type=int, default=720)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--as-of-date", default=None)
    parser.add_argument("--allow-stale-days", type=int, default=3)
    parser.add_argument("--max-global-train-rows", type=int, default=360_000)
    parser.add_argument("--max-board-train-rows", type=int, default=140_000)
    parser.add_argument("--min-board-train-rows", type=int, default=30_000)
    parser.add_argument("--ridge-alpha", type=float, default=100.0)
    parser.add_argument("--hgb-max-iter", type=int, default=80)
    parser.add_argument("--hgb-learning-rate", type=float, default=0.03)
    parser.add_argument("--hgb-max-leaf-nodes", type=int, default=31)
    parser.add_argument("--hgb-l2", type=float, default=0.02)
    parser.add_argument("--top-k", type=int, default=30)
    parser.add_argument(
        "--scores-output",
        default=str(PROJECT_ROOT / "results" / "scores" / "p34_latest_all_a_deployment_scores.csv"),
    )
    parser.add_argument(
        "--diagnostics-output",
        default=str(PROJECT_ROOT / "results" / "metrics" / "p34_latest_all_a_deployment_diagnostics.csv"),
    )
    parser.add_argument(
        "--report-output",
        default=str(PROJECT_ROOT / "results" / "metrics" / "p34_latest_all_a_deployment_report.md"),
    )
    return parser.parse_args()


def latest_feature_rows(features: pd.DataFrame, as_of: pd.Timestamp, allow_stale_days: int, feature_cols: list[str]) -> pd.DataFrame:
    min_date = as_of - pd.Timedelta(days=allow_stale_days)
    rows: list[pd.Series] = []
    for _, group in features.groupby("symbol", sort=False):
        usable = group[group["date"] <= as_of].sort_values("date")
        if usable.empty:
            continue
        row = usable.iloc[-1]
        if pd.Timestamp(row["date"]) < min_date:
            continue
        if row[feature_cols].isna().any():
            continue
        rows.append(row)
    if not rows:
        raise ValueError("No latest feature rows available.")
    return pd.DataFrame(rows).reset_index(drop=True)


def fit_hgb(frame: pd.DataFrame, feature_cols: list[str], args: argparse.Namespace, seed_offset: int) -> HistGradientBoostingRegressor:
    model = HistGradientBoostingRegressor(
        max_iter=args.hgb_max_iter,
        learning_rate=args.hgb_learning_rate,
        max_leaf_nodes=args.hgb_max_leaf_nodes,
        l2_regularization=args.hgb_l2,
        early_stopping=False,
        random_state=args.seed + seed_offset,
    )
    model.fit(frame[feature_cols], frame["train_target"])
    return model


def selected_model_for_horizon(selector: pd.DataFrame, horizon: int) -> str:
    row = selector[selector["horizon"] == horizon]
    if row.empty:
        return "global_hgb"
    return str(row.iloc[0]["selected_model"])


def score_horizon(
    data: pd.DataFrame,
    latest: pd.DataFrame,
    feature_cols: list[str],
    horizon: int,
    selected_model: str,
    args: argparse.Namespace,
) -> tuple[pd.DataFrame, dict]:
    target_col = f"target_return_{horizon}"
    train_full = data.dropna(subset=feature_cols + [target_col]).copy()
    train_full = add_training_target(train_full, target_col, "cross_sectional_zscore")
    train = cap_rows(train_full, args.max_global_train_rows, args.seed + horizon)
    if train.empty:
        raise ValueError(f"No training rows for h{horizon}")

    ridge = make_pipeline(StandardScaler(), Ridge(alpha=args.ridge_alpha))
    ridge.fit(train[feature_cols], train["train_target"])
    global_hgb = fit_hgb(train, feature_cols, args, seed_offset=horizon)

    latest_scored = latest[["symbol", "date", "board_group", "close", "volume"]].copy()
    latest_scored["ridge_score"] = ridge.predict(latest[feature_cols])
    latest_scored["global_hgb_score"] = global_hgb.predict(latest[feature_cols])
    latest_scored["board_moe_hgb_score"] = latest_scored["global_hgb_score"].copy()

    board_experts = 0
    if selected_model == "board_moe_hgb":
        for board, board_train_full in train_full.groupby("board_group", sort=True):
            if len(board_train_full) < args.min_board_train_rows:
                continue
            board_train = cap_rows(board_train_full, args.max_board_train_rows, args.seed + horizon + len(board))
            mask = latest["board_group"] == board
            if not mask.any():
                continue
            expert = fit_hgb(board_train, feature_cols, args, seed_offset=horizon + len(board) * 17)
            latest_scored.loc[mask, "board_moe_hgb_score"] = expert.predict(latest.loc[mask, feature_cols])
            board_experts += 1

    score_col = f"score_h{horizon}"
    latest_scored[score_col] = latest_scored[f"{selected_model}_score"]
    latest_scored[f"rank_h{horizon}"] = latest_scored[score_col].rank(ascending=False, method="min").astype(int)
    denom = max(len(latest_scored) - 1, 1)
    latest_scored[f"percentile_h{horizon}"] = 1.0 - (latest_scored[f"rank_h{horizon}"] - 1.0) / denom
    diagnostics = {
        "horizon": horizon,
        "selected_model": selected_model,
        "train_rows": int(len(train)),
        "train_symbols": int(train["symbol"].nunique()),
        "latest_symbols": int(len(latest_scored)),
        "board_experts": board_experts,
        "latest_date_min": str(latest_scored["date"].min()),
        "latest_date_max": str(latest_scored["date"].max()),
    }
    keep = ["symbol", "date", "board_group", "close", "volume", score_col, f"rank_h{horizon}", f"percentile_h{horizon}"]
    return latest_scored[keep], diagnostics


def merge_scores(frames: list[pd.DataFrame], horizons: list[int], weights: list[float]) -> pd.DataFrame:
    base_cols = ["symbol", "date", "board_group", "close", "volume"]
    merged: pd.DataFrame | None = None
    for frame in frames:
        if merged is None:
            merged = frame.copy()
        else:
            merged = merged.merge(frame, on=base_cols, how="outer")
    if merged is None:
        raise ValueError("No scored frames.")
    weights_arr = np.asarray(weights, dtype=float)
    weights_arr = weights_arr / weights_arr.sum()
    merged["p34_blended_score"] = 0.0
    for horizon, weight in zip(horizons, weights_arr, strict=True):
        merged["p34_blended_score"] += weight * merged[f"percentile_h{horizon}"].fillna(0.5)
    merged["p34_rank"] = merged["p34_blended_score"].rank(ascending=False, method="min").astype(int)
    denom = max(len(merged) - 1, 1)
    merged["p34_percentile"] = 1.0 - (merged["p34_rank"] - 1.0) / denom
    return merged.sort_values(["p34_rank", "symbol"]).reset_index(drop=True)


def write_report(scored: pd.DataFrame, diagnostics: pd.DataFrame, args: argparse.Namespace) -> None:
    report = Path(args.report_output)
    report.parent.mkdir(parents=True, exist_ok=True)
    top = scored.head(args.top_k).copy()
    board_top = (
        scored.sort_values(["board_group", "p34_rank"])
        .groupby("board_group", as_index=False)
        .head(5)
        .sort_values(["board_group", "p34_rank"])
    )
    columns = ["p34_rank", "symbol", "board_group", "date", "close", "p34_blended_score"]
    horizon_cols = []
    for horizon in args.horizons:
        horizon_cols.extend([f"rank_h{horizon}", f"percentile_h{horizon}"])
    lines = [
        "# P34 Latest All-A Research Scoring",
        "",
        "This is a research ranking demo, not investment advice.",
        "",
        f"- sample_size: `{args.sample_size}`",
        f"- top_k: `{args.top_k}`",
        f"- horizons: `{args.horizons}`",
        f"- weights: `{args.weights}`",
        "",
        "## Diagnostics",
        "",
        diagnostics.to_markdown(index=False, floatfmt=".6f"),
        "",
        "## Top Candidates",
        "",
        top[columns + horizon_cols].to_markdown(index=False, floatfmt=".6f"),
        "",
        "## Top By Board",
        "",
        board_top[columns + horizon_cols].to_markdown(index=False, floatfmt=".6f"),
        "",
    ]
    report.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    if len(args.weights) != len(args.horizons):
        raise SystemExit("--weights length must match --horizons length.")
    data_path = Path(args.data)
    manifest_path = Path(args.manifest)
    selector = pd.read_csv(args.selector)

    availability = summarize_availability(data_path, args.start_date)
    eligible = availability[availability["row_count"] >= args.min_history_days].copy()
    manifest = pd.read_csv(manifest_path)
    eligible = eligible.merge(manifest_metadata(manifest), on="symbol", how="left")
    symbols = eligible["symbol"].sort_values().to_numpy()
    rng = np.random.default_rng(args.seed)
    rng.shuffle(symbols)
    sample_size = parse_sample_size(args.sample_size, len(symbols))
    selected_symbols = list(symbols[:sample_size])

    print(f"P34 loading {len(selected_symbols)} symbols", flush=True)
    ohlcv = load_selected_ohlcv(data_path, set(selected_symbols), args.start_date)
    print(f"P34 building features from {len(ohlcv)} OHLCV rows", flush=True)
    features = build_financial_features(ohlcv, horizons=args.horizons, market_symbols=selected_symbols)
    features["board_group"] = features["symbol"].map(infer_board_group)
    feature_cols = [column for column in finlite_feature_columns() if column in features.columns]
    features = features.dropna(subset=feature_cols).copy()
    if args.as_of_date is None:
        as_of = pd.Timestamp(features["date"].max())
    else:
        as_of = pd.Timestamp(args.as_of_date)
    latest = latest_feature_rows(features, as_of, args.allow_stale_days, feature_cols)

    score_frames: list[pd.DataFrame] = []
    diagnostics_rows: list[dict] = []
    for horizon in args.horizons:
        selected_model = selected_model_for_horizon(selector, horizon)
        print(f"P34 h{horizon}: selected_model={selected_model}", flush=True)
        scored_h, diagnostics = score_horizon(features, latest, feature_cols, horizon, selected_model, args)
        score_frames.append(scored_h)
        diagnostics_rows.append(diagnostics)
    scored = merge_scores(score_frames, args.horizons, args.weights)
    manifest_out = manifest_metadata(manifest)
    scored = scored.merge(manifest_out, on="symbol", how="left")
    scored = scored[
        ["p34_rank", "symbol", "name", "market", "board_group", "date", "close", "volume", "p34_blended_score", "p34_percentile"]
        + [column for horizon in args.horizons for column in [f"score_h{horizon}", f"rank_h{horizon}", f"percentile_h{horizon}"]]
    ].sort_values(["p34_rank", "symbol"])
    diagnostics_df = pd.DataFrame(diagnostics_rows)
    Path(args.scores_output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.diagnostics_output).parent.mkdir(parents=True, exist_ok=True)
    scored.to_csv(args.scores_output, index=False)
    diagnostics_df.to_csv(args.diagnostics_output, index=False)
    write_report(scored, diagnostics_df, args)
    print(f"Saved scores: {args.scores_output}", flush=True)
    print(f"Saved diagnostics: {args.diagnostics_output}", flush=True)
    print(f"Saved report: {args.report_output}", flush=True)
    print(scored.head(args.top_k).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
