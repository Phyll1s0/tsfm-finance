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
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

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
    portfolio_by_date,
    rankic_by_date,
    summarize_availability,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="P33 board-neutral audit and board MoE for all-A HGB.")
    parser.add_argument(
        "--data",
        default=str(PROJECT_ROOT / "data" / "processed" / "baostock_all_a_daily_ohlcv.csv"),
    )
    parser.add_argument(
        "--manifest",
        default=str(PROJECT_ROOT / "configs" / "baostock_all_a_universe.csv"),
    )
    parser.add_argument("--sample-size", default="3000")
    parser.add_argument("--horizons", type=int, nargs="+", default=[5, 20, 30])
    parser.add_argument("--start-date", default="2016-01-01")
    parser.add_argument("--train-end", default="2021-12-31")
    parser.add_argument("--val-end", default="2023-12-31")
    parser.add_argument("--min-history-days", type=int, default=720)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--min-assets-per-date", type=int, default=20)
    parser.add_argument("--min-assets-per-board-date", type=int, default=8)
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--cost-bps", type=float, default=10.0)
    parser.add_argument("--max-global-train-rows", type=int, default=320_000)
    parser.add_argument("--max-board-train-rows", type=int, default=120_000)
    parser.add_argument("--min-board-train-rows", type=int, default=30_000)
    parser.add_argument("--ridge-alpha", type=float, default=100.0)
    parser.add_argument("--hgb-max-iter", type=int, default=70)
    parser.add_argument("--hgb-learning-rate", type=float, default=0.03)
    parser.add_argument("--hgb-max-leaf-nodes", type=int, default=31)
    parser.add_argument("--hgb-l2", type=float, default=0.02)
    parser.add_argument(
        "--summary-output",
        default=str(PROJECT_ROOT / "results" / "metrics" / "p33_board_neutral_moe_summary.csv"),
    )
    parser.add_argument(
        "--rankic-output",
        default=str(PROJECT_ROOT / "results" / "metrics" / "p33_board_neutral_moe_rankic_by_date.csv"),
    )
    parser.add_argument(
        "--board-rankic-output",
        default=str(PROJECT_ROOT / "results" / "metrics" / "p33_board_neutral_moe_rankic_by_board_date.csv"),
    )
    parser.add_argument(
        "--portfolio-output",
        default=str(PROJECT_ROOT / "results" / "metrics" / "p33_board_neutral_moe_portfolio_by_date.csv"),
    )
    parser.add_argument(
        "--report-output",
        default=str(PROJECT_ROOT / "results" / "metrics" / "p33_board_neutral_moe_report.md"),
    )
    return parser.parse_args()


def infer_board_group(symbol: str) -> str:
    code = symbol.split(".", 1)[0]
    suffix = symbol.split(".", 1)[1] if "." in symbol else ""
    if suffix == "SS":
        if code.startswith("688"):
            return "sse_star"
        return "sse_main"
    if suffix == "SZ":
        if code.startswith(("300", "301")):
            return "sz_chinext"
        if code.startswith(("002", "003")):
            return "sz_sme"
        return "sz_main"
    if suffix == "BJ":
        return "bse"
    return "other"


def fit_hgb(frame: pd.DataFrame, feature_cols: list[str], args: argparse.Namespace, seed_offset: int = 0) -> HistGradientBoostingRegressor:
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


def neutralize_by_board(frame: pd.DataFrame, score_col: str, target_col: str = "target") -> pd.DataFrame:
    out = frame.copy()
    group_keys = ["date", "board_group"]
    out[f"{score_col}_board_neutral"] = out[score_col] - out.groupby(group_keys)[score_col].transform("mean")
    out["target_board_neutral"] = out[target_col] - out.groupby(group_keys)[target_col].transform("mean")
    return out


def rankic_board_neutral(frame: pd.DataFrame, score_col: str, args: argparse.Namespace) -> pd.DataFrame:
    neutral = neutralize_by_board(frame, score_col)
    return rankic_by_date(
        neutral.rename(columns={f"{score_col}_board_neutral": "score", "target_board_neutral": "target_neutral"}),
        "score",
        target_col="target_neutral",
        min_assets=args.min_assets_per_date,
    )


def rankic_within_board(frame: pd.DataFrame, score_col: str, args: argparse.Namespace) -> pd.DataFrame:
    rows: list[dict] = []
    for (date, board), group in frame.groupby(["date", "board_group"], sort=True):
        group = group[[score_col, "target"]].replace([np.inf, -np.inf], np.nan).dropna()
        if (
            len(group) < args.min_assets_per_board_date
            or group[score_col].nunique() < 2
            or group["target"].nunique() < 2
        ):
            continue
        rows.append(
            {
                "date": date,
                "board_group": board,
                "rankic": float(group[score_col].corr(group["target"], method="spearman")),
                "asset_count": int(len(group)),
            }
        )
    return pd.DataFrame(rows)


def summarize_score(
    frame: pd.DataFrame,
    score_col: str,
    model_name: str,
    sample_label: str,
    horizon: int,
    args: argparse.Namespace,
) -> tuple[dict, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    raw_rankic = rankic_by_date(frame, score_col, min_assets=args.min_assets_per_date)
    neutral_rankic = rankic_board_neutral(frame, score_col, args)
    board_rankic = rankic_within_board(frame, score_col, args)
    portfolio = portfolio_by_date(
        frame,
        score_col,
        top_k=args.top_k,
        cost_bps=args.cost_bps,
        min_assets=args.min_assets_per_date,
    )

    raw_rankic = raw_rankic.assign(sample_label=sample_label, horizon=horizon, model=model_name, metric="raw_rankic")
    neutral_rankic = neutral_rankic.assign(
        sample_label=sample_label,
        horizon=horizon,
        model=model_name,
        metric="board_neutral_rankic",
    )
    rankic = pd.concat([raw_rankic, neutral_rankic], ignore_index=True)
    board_rankic = board_rankic.assign(sample_label=sample_label, horizon=horizon, model=model_name)
    portfolio = portfolio.assign(sample_label=sample_label, horizon=horizon, model=model_name)

    summary = {
        "sample_label": sample_label,
        "horizon": horizon,
        "model": model_name,
        "asset_count": int(frame["symbol"].nunique()),
        "test_dates": int(raw_rankic["date"].nunique()) if not raw_rankic.empty else 0,
        "raw_rankic_mean": float(raw_rankic["rankic"].mean()) if not raw_rankic.empty else np.nan,
        "raw_positive_rate": float((raw_rankic["rankic"] > 0).mean()) if not raw_rankic.empty else np.nan,
        "board_neutral_rankic_mean": float(neutral_rankic["rankic"].mean()) if not neutral_rankic.empty else np.nan,
        "board_neutral_positive_rate": float((neutral_rankic["rankic"] > 0).mean())
        if not neutral_rankic.empty
        else np.nan,
        "within_board_rankic_mean": float(board_rankic["rankic"].mean()) if not board_rankic.empty else np.nan,
        "within_board_positive_rate": float((board_rankic["rankic"] > 0).mean()) if not board_rankic.empty else np.nan,
        "mean_top_minus_bottom_return": float(portfolio["top_minus_bottom_return"].mean())
        if not portfolio.empty
        else np.nan,
        "mean_net_long_only_return": float(portfolio["net_long_only_return"].mean()) if not portfolio.empty else np.nan,
        "mean_turnover": float(portfolio["turnover"].mean()) if not portfolio.empty else np.nan,
    }
    return summary, rankic, board_rankic, portfolio


def write_report(summary: pd.DataFrame, args: argparse.Namespace) -> None:
    path = Path(args.report_output)
    path.parent.mkdir(parents=True, exist_ok=True)
    best_raw = summary.sort_values(["horizon", "raw_rankic_mean"], ascending=[True, False]).groupby("horizon").head(1)
    best_neutral = (
        summary.sort_values(["horizon", "board_neutral_rankic_mean"], ascending=[True, False])
        .groupby("horizon")
        .head(1)
    )
    lines = [
        "# P33 Board-neutral MoE Audit",
        "",
        "目的：检验 P31b HGB 的强结果是否只是押中了主板/创业板/科创板等板块 beta，并测试板块专家 MoE 是否有增益。",
        "",
        f"- sample_size: `{args.sample_size}`",
        "- board groups: sse_main / sse_star / sz_main / sz_sme / sz_chinext",
        f"- global_train_cap: `{args.max_global_train_rows}`",
        f"- board_train_cap: `{args.max_board_train_rows}`",
        "",
        "## Best Raw RankIC",
        "",
        best_raw[
            [
                "horizon",
                "model",
                "raw_rankic_mean",
                "board_neutral_rankic_mean",
                "within_board_rankic_mean",
                "mean_net_long_only_return",
            ]
        ].to_markdown(index=False, floatfmt=".6f"),
        "",
        "## Best Board-neutral RankIC",
        "",
        best_neutral[
            [
                "horizon",
                "model",
                "raw_rankic_mean",
                "board_neutral_rankic_mean",
                "within_board_rankic_mean",
                "mean_net_long_only_return",
            ]
        ].to_markdown(index=False, floatfmt=".6f"),
        "",
        "## Full Summary",
        "",
        summary[
            [
                "horizon",
                "model",
                "raw_rankic_mean",
                "board_neutral_rankic_mean",
                "within_board_rankic_mean",
                "mean_top_minus_bottom_return",
                "mean_net_long_only_return",
                "mean_turnover",
            ]
        ].sort_values(["horizon", "model"]).to_markdown(index=False, floatfmt=".6f"),
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    data_path = Path(args.data)
    manifest_path = Path(args.manifest)
    availability = summarize_availability(data_path, args.start_date)
    eligible = availability[availability["row_count"] >= args.min_history_days].copy()
    manifest = pd.read_csv(manifest_path)
    eligible = eligible.merge(manifest_metadata(manifest), on="symbol", how="left")
    symbols = eligible["symbol"].sort_values().to_numpy()
    rng = np.random.default_rng(args.seed)
    rng.shuffle(symbols)
    sample_size = parse_sample_size(args.sample_size, len(symbols))
    selected_symbols = list(symbols[:sample_size])
    sample_label = "all" if sample_size == len(symbols) else str(sample_size)

    print(f"P33 sample {sample_label}: loading {len(selected_symbols)} symbols", flush=True)
    ohlcv = load_selected_ohlcv(data_path, set(selected_symbols), args.start_date)
    print(f"P33 sample {sample_label}: building features from {len(ohlcv)} OHLCV rows", flush=True)
    features = build_financial_features(
        ohlcv,
        horizons=args.horizons,
        market_symbols=selected_symbols,
        train_end=args.train_end,
        val_end=args.val_end,
    )
    features["board_group"] = features["symbol"].map(infer_board_group)
    feature_cols = [column for column in finlite_feature_columns() if column in features.columns]
    features = features.dropna(subset=feature_cols).copy()

    summary_rows: list[dict] = []
    rankic_frames: list[pd.DataFrame] = []
    board_rankic_frames: list[pd.DataFrame] = []
    portfolio_frames: list[pd.DataFrame] = []

    for horizon in args.horizons:
        print(f"P33 h{horizon}: training global and board experts", flush=True)
        target_col = f"target_return_{horizon}"
        data = features.dropna(subset=feature_cols + [target_col]).copy()
        data = add_training_target(data, target_col, "cross_sectional_zscore")
        train_full = data[data["split"] == "train"].copy()
        test = data[data["split"] == "test"].copy()
        train_global = cap_rows(train_full, args.max_global_train_rows, args.seed + horizon)
        if train_global.empty or test.empty:
            print(f"P33 h{horizon}: empty split, skipped", flush=True)
            continue

        ridge = make_pipeline(StandardScaler(), Ridge(alpha=args.ridge_alpha))
        ridge.fit(train_global[feature_cols], train_global["train_target"])
        global_hgb = fit_hgb(train_global, feature_cols, args, seed_offset=horizon)

        test_eval = test[["date", "symbol", "board_group", "target"]].copy()
        test_eval["ridge_score"] = ridge.predict(test[feature_cols])
        test_eval["global_hgb_score"] = global_hgb.predict(test[feature_cols])
        test_eval["board_moe_hgb_score"] = test_eval["global_hgb_score"].copy()

        for board, board_train_full in train_full.groupby("board_group", sort=True):
            if len(board_train_full) < args.min_board_train_rows:
                print(f"P33 h{horizon}: board {board} skipped train_rows={len(board_train_full)}", flush=True)
                continue
            board_train = cap_rows(board_train_full, args.max_board_train_rows, args.seed + horizon + len(board))
            board_test_mask = test["board_group"] == board
            if not board_test_mask.any():
                continue
            expert = fit_hgb(board_train, feature_cols, args, seed_offset=horizon + len(board) * 17)
            test_eval.loc[board_test_mask, "board_moe_hgb_score"] = expert.predict(test.loc[board_test_mask, feature_cols])
            print(
                f"P33 h{horizon}: board {board} expert train_rows={len(board_train)} test_rows={int(board_test_mask.sum())}",
                flush=True,
            )

        for score_col, model_name in [
            ("ridge_score", "ridge"),
            ("global_hgb_score", "global_hgb"),
            ("board_moe_hgb_score", "board_moe_hgb"),
        ]:
            summary, rankic, board_rankic, portfolio = summarize_score(
                test_eval,
                score_col,
                model_name,
                sample_label,
                horizon,
                args,
            )
            summary_rows.append(summary)
            rankic_frames.append(rankic)
            board_rankic_frames.append(board_rankic)
            portfolio_frames.append(portfolio)

        summary_df = pd.DataFrame(summary_rows)
        Path(args.summary_output).parent.mkdir(parents=True, exist_ok=True)
        summary_df.to_csv(args.summary_output, index=False)
        pd.concat(rankic_frames, ignore_index=True).to_csv(args.rankic_output, index=False)
        pd.concat(board_rankic_frames, ignore_index=True).to_csv(args.board_rankic_output, index=False)
        pd.concat(portfolio_frames, ignore_index=True).to_csv(args.portfolio_output, index=False)
        write_report(summary_df, args)
        print(f"P33 h{horizon}: saved partial outputs", flush=True)

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(args.summary_output, index=False)
    pd.concat(rankic_frames, ignore_index=True).to_csv(args.rankic_output, index=False)
    pd.concat(board_rankic_frames, ignore_index=True).to_csv(args.board_rankic_output, index=False)
    pd.concat(portfolio_frames, ignore_index=True).to_csv(args.portfolio_output, index=False)
    write_report(summary_df, args)
    print(f"Saved summary: {args.summary_output}", flush=True)
    print(summary_df.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
