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

from tsfm_finance.data.features import build_financial_features, finlite_feature_columns


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="P30 all-A scale-effect benchmark.")
    parser.add_argument(
        "--data",
        default=str(PROJECT_ROOT / "data" / "processed" / "baostock_all_a_daily_ohlcv.csv"),
    )
    parser.add_argument(
        "--manifest",
        default=str(PROJECT_ROOT / "configs" / "baostock_all_a_universe.csv"),
    )
    parser.add_argument("--horizons", type=int, nargs="+", default=[5, 20, 30])
    parser.add_argument("--sample-sizes", nargs="+", default=["50", "100", "300", "1000"])
    parser.add_argument("--start-date", default="2016-01-01")
    parser.add_argument("--train-end", default="2021-12-31")
    parser.add_argument("--val-end", default="2023-12-31")
    parser.add_argument("--min-history-days", type=int, default=720)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--alphas", type=float, nargs="+", default=[0.01, 0.1, 1.0, 10.0, 100.0])
    parser.add_argument(
        "--target-transform",
        choices=["raw", "cross_sectional_demean", "cross_sectional_zscore"],
        default="cross_sectional_zscore",
    )
    parser.add_argument("--min-assets-per-date", type=int, default=20)
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--cost-bps", type=float, default=10.0)
    parser.add_argument("--max-train-rows", type=int, default=0, help="0 means no cap.")
    parser.add_argument("--max-val-rows", type=int, default=0, help="0 means no cap.")
    parser.add_argument(
        "--summary-output",
        default=str(PROJECT_ROOT / "results" / "metrics" / "p30_all_a_scale_effect_summary.csv"),
    )
    parser.add_argument(
        "--rankic-output",
        default=str(PROJECT_ROOT / "results" / "metrics" / "p30_all_a_scale_effect_rankic_by_date.csv"),
    )
    parser.add_argument(
        "--portfolio-output",
        default=str(PROJECT_ROOT / "results" / "metrics" / "p30_all_a_scale_effect_portfolio_by_date.csv"),
    )
    parser.add_argument(
        "--report-output",
        default=str(PROJECT_ROOT / "results" / "metrics" / "p30_all_a_scale_effect_report.md"),
    )
    return parser.parse_args()


def parse_sample_size(value: str, eligible_count: int) -> int:
    value = str(value).strip().lower()
    if value in {"all", "full"}:
        return eligible_count
    size = int(value)
    if size <= 0:
        raise ValueError(f"sample size must be positive: {value}")
    return min(size, eligible_count)


def manifest_metadata(manifest: pd.DataFrame) -> pd.DataFrame:
    columns = ["symbol"]
    for column in ["name", "market"]:
        if column in manifest.columns:
            columns.append(column)
    metadata = manifest[columns].copy()
    if "name" not in metadata.columns:
        metadata["name"] = ""
    if "market" not in metadata.columns:
        metadata["market"] = ""
    return metadata[["symbol", "name", "market"]].drop_duplicates("symbol")


def load_selected_ohlcv(path: Path, selected_symbols: set[str], start_date: str) -> pd.DataFrame:
    chunks: list[pd.DataFrame] = []
    for chunk in pd.read_csv(path, chunksize=500_000):
        chunk["symbol"] = chunk["symbol"].astype(str)
        chunk = chunk[chunk["symbol"].isin(selected_symbols)].copy()
        if chunk.empty:
            continue
        chunk["date"] = pd.to_datetime(chunk["date"], errors="coerce")
        chunk = chunk[chunk["date"] >= pd.Timestamp(start_date)]
        if not chunk.empty:
            chunks.append(chunk)
    if not chunks:
        return pd.DataFrame(columns=["symbol", "date", "open", "high", "low", "close", "volume"])
    return pd.concat(chunks, ignore_index=True)


def summarize_availability(path: Path, start_date: str) -> pd.DataFrame:
    parts: list[pd.DataFrame] = []
    for chunk in pd.read_csv(path, usecols=["symbol", "date"], chunksize=1_000_000):
        chunk["date"] = pd.to_datetime(chunk["date"], errors="coerce")
        chunk = chunk[chunk["date"] >= pd.Timestamp(start_date)]
        if chunk.empty:
            continue
        parts.append(
            chunk.groupby("symbol", as_index=False).agg(
                row_count=("date", "count"),
                start_date=("date", "min"),
                end_date=("date", "max"),
            )
        )
    if not parts:
        return pd.DataFrame(columns=["symbol", "row_count", "start_date", "end_date"])
    summary = pd.concat(parts, ignore_index=True)
    return (
        summary.groupby("symbol", as_index=False)
        .agg(row_count=("row_count", "sum"), start_date=("start_date", "min"), end_date=("end_date", "max"))
        .sort_values("symbol")
    )


def add_training_target(frame: pd.DataFrame, target_col: str, transform: str) -> pd.DataFrame:
    data = frame.copy()
    data["target"] = data[target_col]
    if transform == "raw":
        data["train_target"] = data["target"]
        return data
    grouped = data.groupby("date")["target"]
    center = grouped.transform("mean")
    if transform == "cross_sectional_demean":
        data["train_target"] = data["target"] - center
        return data
    scale = grouped.transform(lambda values: values.std(ddof=0)).replace(0, np.nan)
    data["train_target"] = ((data["target"] - center) / scale).fillna(0.0)
    return data


def cap_rows(frame: pd.DataFrame, max_rows: int, seed: int) -> pd.DataFrame:
    if max_rows <= 0 or len(frame) <= max_rows:
        return frame
    return frame.sample(n=max_rows, random_state=seed).sort_values(["date", "symbol"])


def rankic_by_date(
    frame: pd.DataFrame,
    score_col: str,
    target_col: str = "target",
    min_assets: int = 20,
) -> pd.DataFrame:
    rows: list[dict] = []
    for current_date, group in frame.groupby("date", sort=True):
        group = group[[score_col, target_col]].replace([np.inf, -np.inf], np.nan).dropna()
        if len(group) < min_assets or group[score_col].nunique() < 2 or group[target_col].nunique() < 2:
            continue
        rows.append(
            {
                "date": current_date,
                "rankic": float(group[score_col].corr(group[target_col], method="spearman")),
                "asset_count": int(len(group)),
            }
        )
    return pd.DataFrame(rows)


def portfolio_by_date(
    frame: pd.DataFrame,
    score_col: str,
    target_col: str = "target",
    top_k: int = 20,
    cost_bps: float = 10.0,
    min_assets: int = 20,
) -> pd.DataFrame:
    rows: list[dict] = []
    previous_top: set[str] | None = None
    cost = cost_bps / 10_000.0
    for current_date, group in frame.groupby("date", sort=True):
        group = group[["symbol", score_col, target_col]].replace([np.inf, -np.inf], np.nan).dropna()
        if len(group) < min_assets:
            continue
        dynamic_k = min(top_k, max(1, len(group) // 10))
        ordered = group.sort_values([score_col, "symbol"], ascending=[False, True])
        top = ordered.head(dynamic_k)
        bottom = ordered.tail(dynamic_k)
        top_symbols = set(top["symbol"])
        if previous_top is None:
            turnover = 1.0
        else:
            turnover = 1.0 - (len(top_symbols & previous_top) / max(len(top_symbols), 1))
        previous_top = top_symbols
        long_return = float(top[target_col].mean())
        rows.append(
            {
                "date": current_date,
                "top_k": int(dynamic_k),
                "long_only_return": long_return,
                "bottom_return": float(bottom[target_col].mean()),
                "top_minus_bottom_return": long_return - float(bottom[target_col].mean()),
                "turnover": float(turnover),
                "net_long_only_return": long_return - cost * turnover,
            }
        )
    return pd.DataFrame(rows)


def max_drawdown(returns: pd.Series) -> float:
    if returns.empty:
        return float("nan")
    equity = (1.0 + returns.fillna(0.0)).cumprod()
    drawdown = equity / equity.cummax() - 1.0
    return float(drawdown.min())


def summarize_score(
    frame: pd.DataFrame,
    score_col: str,
    score_name: str,
    scale_label: str,
    scale_size: int,
    horizon: int,
    best_alpha: float | None,
    val_rankic: float | None,
    args: argparse.Namespace,
) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    rankic = rankic_by_date(frame, score_col, min_assets=args.min_assets_per_date)
    portfolio = portfolio_by_date(
        frame,
        score_col,
        top_k=args.top_k,
        cost_bps=args.cost_bps,
        min_assets=args.min_assets_per_date,
    )
    if not rankic.empty:
        mean_rankic = float(rankic["rankic"].mean())
        rankic_std = float(rankic["rankic"].std(ddof=0))
        positive_rate = float((rankic["rankic"] > 0).mean())
    else:
        mean_rankic = rankic_std = positive_rate = float("nan")
    if not portfolio.empty:
        mean_spread = float(portfolio["top_minus_bottom_return"].mean())
        mean_long = float(portfolio["long_only_return"].mean())
        mean_net = float(portfolio["net_long_only_return"].mean())
        mean_turnover = float(portfolio["turnover"].mean())
        mdd = max_drawdown(portfolio["net_long_only_return"])
        avg_top_k = float(portfolio["top_k"].mean())
    else:
        mean_spread = mean_long = mean_net = mean_turnover = mdd = avg_top_k = float("nan")

    rankic = rankic.assign(scale_label=scale_label, scale_size=scale_size, horizon=horizon, score=score_name)
    portfolio = portfolio.assign(scale_label=scale_label, scale_size=scale_size, horizon=horizon, score=score_name)
    summary = {
        "scale_label": scale_label,
        "scale_size": scale_size,
        "horizon": horizon,
        "score": score_name,
        "asset_count": int(frame["symbol"].nunique()),
        "test_rows": int(len(frame)),
        "test_dates": int(rankic["date"].nunique()) if not rankic.empty else 0,
        "best_alpha": best_alpha if best_alpha is not None else np.nan,
        "val_rankic": val_rankic if val_rankic is not None else np.nan,
        "test_rankic_mean": mean_rankic,
        "test_rankic_std": rankic_std,
        "test_rankic_positive_rate": positive_rate,
        "mean_top_minus_bottom_return": mean_spread,
        "mean_long_only_return": mean_long,
        "mean_net_long_only_return": mean_net,
        "mean_turnover": mean_turnover,
        "max_drawdown": mdd,
        "avg_top_k": avg_top_k,
    }
    return summary, rankic, portfolio


def fit_ridge_for_horizon(
    data: pd.DataFrame,
    feature_cols: list[str],
    horizon: int,
    args: argparse.Namespace,
) -> tuple[pd.DataFrame, float, float, dict[str, int]]:
    target_col = f"target_return_{horizon}"
    horizon_data = data.dropna(subset=feature_cols + [target_col]).copy()
    horizon_data = add_training_target(horizon_data, target_col, args.target_transform)
    train = horizon_data[horizon_data["split"] == "train"].copy()
    val = horizon_data[horizon_data["split"] == "val"].copy()
    test = horizon_data[horizon_data["split"] == "test"].copy()
    if train.empty or val.empty or test.empty:
        raise RuntimeError(f"empty split for horizon={horizon}")
    train = cap_rows(train, args.max_train_rows, args.seed + horizon)
    val_for_fit = cap_rows(val, args.max_val_rows, args.seed + 1000 + horizon)

    best_alpha = args.alphas[0]
    best_rankic = -np.inf
    for alpha in args.alphas:
        model = make_pipeline(StandardScaler(), Ridge(alpha=alpha))
        model.fit(train[feature_cols], train["train_target"])
        val_eval = val.copy()
        val_eval["ridge_score"] = model.predict(val[feature_cols])
        rankic = rankic_by_date(val_eval, "ridge_score", min_assets=args.min_assets_per_date)
        mean_rankic = float(rankic["rankic"].mean()) if not rankic.empty else -np.inf
        if mean_rankic > best_rankic:
            best_alpha = alpha
            best_rankic = mean_rankic

    fit_data = pd.concat([train, val_for_fit], ignore_index=True)
    final_model = make_pipeline(StandardScaler(), Ridge(alpha=best_alpha))
    final_model.fit(fit_data[feature_cols], fit_data["train_target"])
    test = test.copy()
    test["ridge_score"] = final_model.predict(test[feature_cols])
    diagnostics = {
        "train_rows": int(len(train)),
        "val_rows": int(len(val)),
        "val_fit_rows": int(len(val_for_fit)),
        "test_rows": int(len(test)),
    }
    return test, float(best_alpha), float(best_rankic), diagnostics


def write_report(summary: pd.DataFrame, args: argparse.Namespace, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ridge = summary[summary["score"] == "kline_ridge"].copy()
    best_rows = (
        ridge.sort_values(["horizon", "test_rankic_mean"], ascending=[True, False])
        .groupby("horizon", as_index=False)
        .head(1)
        .sort_values("horizon")
    )
    lines = [
        "# P30 All-A Scale Effect Benchmark",
        "",
        "目的：验证扩大到全 A 股数据后，FinLite K线特征 + 横截面 Ridge 排名模型是否出现规模效应。",
        "",
        "协议：",
        "",
        f"- 数据：`{args.data}`",
        f"- 训练/验证/测试：train <= {args.train_end}，val <= {args.val_end}，test > {args.val_end}",
        f"- 标签：未来 h 日 log return，训练标签变换：`{args.target_transform}`",
        f"- 成本口径：long-only Top-K 扣 {args.cost_bps:.1f} bps，Top-K=min({args.top_k}, 当日资产数/10)",
        "- 对照分数：`kline_ridge`、`momentum_20`、`reversal_5`、`vol_adjusted_momentum_20`",
        "",
    ]
    if not best_rows.empty:
        lines.extend(["## 当前最优 Ridge 读数", ""])
        lines.append(
            best_rows[
                [
                    "horizon",
                    "scale_label",
                    "scale_size",
                    "test_rankic_mean",
                    "test_rankic_positive_rate",
                    "mean_top_minus_bottom_return",
                    "mean_net_long_only_return",
                ]
            ].to_markdown(index=False, floatfmt=".6f")
        )
        lines.append("")
    lines.extend(["## 完整汇总", ""])
    display = summary.sort_values(["horizon", "scale_size", "score"])[
        [
            "scale_label",
            "horizon",
            "score",
            "asset_count",
            "test_dates",
            "val_rankic",
            "test_rankic_mean",
            "test_rankic_positive_rate",
            "mean_top_minus_bottom_return",
            "mean_net_long_only_return",
            "mean_turnover",
            "max_drawdown",
        ]
    ]
    lines.append(display.to_markdown(index=False, floatfmt=".6f"))
    lines.extend(
        [
            "",
            "解释边界：这是离线历史 benchmark，不是实盘收益承诺；真正实盘口径仍需 P28 ledger 等未来标签回填。",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def save_outputs(
    summary_rows: list[dict],
    rankic_frames: list[pd.DataFrame],
    portfolio_frames: list[pd.DataFrame],
    args: argparse.Namespace,
) -> None:
    if not summary_rows:
        return
    summary = pd.DataFrame(summary_rows).sort_values(["horizon", "scale_size", "score"])
    rankic_by_date_all = pd.concat(rankic_frames, ignore_index=True) if rankic_frames else pd.DataFrame()
    portfolio_by_date_all = pd.concat(portfolio_frames, ignore_index=True) if portfolio_frames else pd.DataFrame()

    summary_path = Path(args.summary_output)
    rankic_path = Path(args.rankic_output)
    portfolio_path = Path(args.portfolio_output)
    report_path = Path(args.report_output)
    for path in [summary_path, rankic_path, portfolio_path, report_path]:
        path.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(summary_path, index=False)
    rankic_by_date_all.to_csv(rankic_path, index=False)
    portfolio_by_date_all.to_csv(portfolio_path, index=False)
    write_report(summary, args, report_path)


def main() -> None:
    args = parse_args()
    data_path = Path(args.data)
    manifest_path = Path(args.manifest)
    if not data_path.exists():
        raise SystemExit(f"Missing data file: {data_path}")
    if not manifest_path.exists():
        raise SystemExit(f"Missing manifest file: {manifest_path}")

    availability = summarize_availability(data_path, args.start_date)
    eligible = availability[availability["row_count"] >= args.min_history_days].copy()
    manifest = pd.read_csv(manifest_path)
    eligible = eligible.merge(manifest_metadata(manifest), on="symbol", how="left")
    if eligible.empty:
        raise SystemExit("No symbols satisfy --min-history-days.")
    rng = np.random.default_rng(args.seed)
    shuffled_symbols = eligible["symbol"].sort_values().to_numpy()
    rng.shuffle(shuffled_symbols)

    summary_rows: list[dict] = []
    rankic_frames: list[pd.DataFrame] = []
    portfolio_frames: list[pd.DataFrame] = []

    for raw_size in args.sample_sizes:
        scale_size = parse_sample_size(raw_size, len(shuffled_symbols))
        scale_label = "all" if scale_size == len(shuffled_symbols) else str(scale_size)
        try:
            selected_symbols = list(shuffled_symbols[:scale_size])
            print(f"Scale {scale_label}: loading {len(selected_symbols)} symbols")
            ohlcv = load_selected_ohlcv(data_path, set(selected_symbols), args.start_date)
            if ohlcv.empty:
                print(f"Scale {scale_label}: no OHLCV rows, skipped")
                continue
            print(f"Scale {scale_label}: building features from {len(ohlcv)} OHLCV rows")
            features = build_financial_features(
                ohlcv,
                horizons=args.horizons,
                market_symbols=selected_symbols,
                train_end=args.train_end,
                val_end=args.val_end,
            )
            feature_cols = [column for column in finlite_feature_columns() if column in features.columns]
            features = features.dropna(subset=feature_cols).copy()
            for horizon in args.horizons:
                print(f"Scale {scale_label}: fitting h{horizon}")
                test, best_alpha, val_rankic, diagnostics = fit_ridge_for_horizon(features, feature_cols, horizon, args)
                test["momentum_20"] = test["return_mean_20"]
                test["reversal_5"] = -test["return_mean_5"]
                test["vol_adjusted_momentum_20"] = test["kline_trend_strength_20"]
                for score_col, score_name in [
                    ("ridge_score", "kline_ridge"),
                    ("momentum_20", "momentum_20"),
                    ("reversal_5", "reversal_5"),
                    ("vol_adjusted_momentum_20", "vol_adjusted_momentum_20"),
                ]:
                    summary, rankic, portfolio = summarize_score(
                        test,
                        score_col,
                        score_name,
                        scale_label,
                        scale_size,
                        horizon,
                        best_alpha if score_name == "kline_ridge" else None,
                        val_rankic if score_name == "kline_ridge" else None,
                        args,
                    )
                    summary.update(diagnostics)
                    summary_rows.append(summary)
                    rankic_frames.append(rankic)
                    portfolio_frames.append(portfolio)
                save_outputs(summary_rows, rankic_frames, portfolio_frames, args)
            save_outputs(summary_rows, rankic_frames, portfolio_frames, args)
        except Exception as exc:  # noqa: BLE001 - preserve previous scale outputs and continue.
            print(f"Scale {scale_label}: failed with {type(exc).__name__}: {exc}")
            save_outputs(summary_rows, rankic_frames, portfolio_frames, args)
            continue

    save_outputs(summary_rows, rankic_frames, portfolio_frames, args)

    summary_path = Path(args.summary_output)
    rankic_path = Path(args.rankic_output)
    portfolio_path = Path(args.portfolio_output)
    report_path = Path(args.report_output)

    print(f"Saved summary: {summary_path}")
    print(f"Saved rankic: {rankic_path}")
    print(f"Saved portfolio: {portfolio_path}")
    print(f"Saved report: {report_path}")
    if summary_path.exists():
        summary = pd.read_csv(summary_path)
        print(summary[summary["score"] == "kline_ridge"].to_string(index=False))


if __name__ == "__main__":
    main()
