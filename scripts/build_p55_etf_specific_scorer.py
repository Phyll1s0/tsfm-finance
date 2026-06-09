#!/usr/bin/env python3
"""P55 ETF-specific scorer for the user's watchlist.

P54 intentionally scores A-share stocks with the P53 TSFM alpha plus a
deployment guard. It does not cover ETF/fund symbols. P55 fills that gap with
a lightweight ETF-specific rank adapter trained only on yfinance ETF/fund
history from the personal watchlist.

This is a deployment-coverage experiment, not a claim that we retrained the
full P53 token model for ETFs.
"""

from __future__ import annotations

import argparse
import math
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from tsfm_finance.data.features import build_financial_features, finlite_feature_columns


METRICS_DIR = PROJECT_ROOT / "results" / "metrics"
SCORES_DIR = PROJECT_ROOT / "results" / "scores"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build P55 ETF-specific watchlist scorer.")
    parser.add_argument(
        "--train-features",
        default=str(PROJECT_ROOT / "data" / "processed" / "p15_finlite_personal_watchlist_etf_features_h5_h20_h30.csv"),
    )
    parser.add_argument(
        "--latest-ohlcv",
        default=str(PROJECT_ROOT / "data" / "processed" / "yfinance_personal_watchlist_daily_ohlcv_latest.csv"),
    )
    parser.add_argument(
        "--universe-config",
        default=str(PROJECT_ROOT / "configs" / "stock_universes.csv"),
    )
    parser.add_argument("--horizons", type=int, nargs="+", default=[5, 20, 30])
    parser.add_argument("--alphas", type=float, nargs="+", default=[0.01, 0.1, 1.0, 10.0, 100.0, 1000.0])
    parser.add_argument("--min-assets", type=int, default=12)
    parser.add_argument("--purged-embargo", action="store_true")
    parser.add_argument("--output-prefix", default="p55_etf_specific_scorer")
    return parser.parse_args()


def safe_float(value: object) -> float:
    try:
        out = float(value)
    except Exception:
        return float("nan")
    return out


def fmt(value: float, digits: int = 6) -> str:
    if pd.isna(value):
        return "n/a"
    return f"{float(value):.{digits}f}"


def pct(value: float) -> str:
    if pd.isna(value):
        return "n/a"
    return f"{float(value) * 100:.2f}%"


def rank_score_by_date(frame: pd.DataFrame, col: str) -> pd.Series:
    return frame.groupby("date")[col].rank(method="average", pct=True) - 0.5


def coarse_etf_theme(theme: object) -> str:
    text = str(theme) if not pd.isna(theme) else ""
    if any(key in text for key in ["csi300", "csi_a500", "shanghai_composite", "szse50", "small_cap"]):
        return "broad_beta"
    if any(key in text for key in ["chinext", "star50", "star_ai", "cloud", "robotics", "semiconductor", "communication", "intelligent_manufacturing"]):
        return "ai_tech"
    if any(key in text for key in ["hk_tech", "hk_internet", "nasdaq100"]):
        return "global_tech"
    if any(key in text for key in ["medical", "healthcare"]):
        return "healthcare"
    if "securities" in text:
        return "finance"
    if any(key in text for key in ["gold", "oil_gas", "nonferrous", "rare_earth", "chemical"]):
        return "commodity_cycle"
    if any(key in text for key in ["green_energy", "ev_battery"]):
        return "new_energy"
    if any(key in text for key in ["aerospace", "military"]):
        return "defense"
    if "game" in text:
        return "digital_consumer"
    return "other_etf"


def load_etf_metadata(config_path: Path) -> pd.DataFrame:
    if not config_path.exists():
        return pd.DataFrame(columns=["symbol", "symbol_name", "etf_theme", "theme_group"])
    config = pd.read_csv(config_path)
    required = {"symbol", "name", "region", "theme"}
    if not required.issubset(config.columns):
        return pd.DataFrame(columns=["symbol", "symbol_name", "etf_theme", "theme_group"])
    etfs = config[config["region"].astype(str).str.contains("etf", na=False)].copy()
    etfs = etfs[["symbol", "name", "theme"]].drop_duplicates("symbol")
    etfs = etfs.rename(columns={"name": "symbol_name", "theme": "etf_theme"})
    etfs["theme_group"] = etfs["etf_theme"].map(coarse_etf_theme)
    return etfs


def apply_etf_metadata(features: pd.DataFrame, metadata: pd.DataFrame) -> pd.DataFrame:
    if metadata.empty:
        out = features.copy()
        out["symbol_name"] = out.get("symbol_name", out["symbol"])
        out["etf_theme"] = out.get("etf_theme", out.get("theme_group", "unknown_etf"))
        return out
    meta = metadata.set_index("symbol")
    out = features.copy()
    out["symbol_name"] = out["symbol"].map(meta["symbol_name"]).fillna(out["symbol"])
    out["etf_theme"] = out["symbol"].map(meta["etf_theme"]).fillna(out.get("theme_group", "unknown_etf"))
    mapped_group = out["symbol"].map(meta["theme_group"])
    out["theme_group"] = mapped_group.fillna(out.get("theme_group", "other_etf"))
    return out


def add_train_target(frame: pd.DataFrame, target_col: str) -> pd.DataFrame:
    frame = frame.copy()
    frame["train_target"] = frame[target_col] - frame.groupby("date")[target_col].transform("mean")
    return frame


def apply_horizon_purge(frame: pd.DataFrame, horizon: int) -> pd.DataFrame:
    """Drop rows whose future h-step label crosses the split boundary."""
    ordered = frame.sort_values(["symbol", "date"]).copy()
    ordered["future_split_for_label"] = ordered.groupby("symbol")["split"].shift(-horizon)
    keep = ordered["split"].eq(ordered["future_split_for_label"])
    return ordered[keep].drop(columns=["future_split_for_label"]).copy()


def rank_ic(frame: pd.DataFrame, pred_col: str = "pred_score", target_col: str = "true_return") -> float:
    clean = frame.dropna(subset=[pred_col, target_col])
    if len(clean) < 3 or clean[pred_col].nunique() < 2 or clean[target_col].nunique() < 2:
        return float("nan")
    return float(clean[pred_col].rank(method="average").corr(clean[target_col].rank(method="average")))


def summarize_rankic(directions: pd.DataFrame, min_assets: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    for (horizon, model, date), group in directions.groupby(["horizon", "model", "date"], sort=True):
        if len(group) < min_assets:
            continue
        rows.append(
            {
                "horizon": int(horizon),
                "model": model,
                "date": date,
                "asset_count": int(len(group)),
                "rank_ic": rank_ic(group),
            }
        )
    by_date = pd.DataFrame(rows)
    if by_date.empty:
        return by_date, pd.DataFrame()

    def ir(values: pd.Series) -> float:
        clean = values.dropna()
        std = clean.std(ddof=1)
        if clean.empty or not np.isfinite(std) or std == 0:
            return float("nan")
        return float(clean.mean() / std)

    summary = (
        by_date.groupby(["horizon", "model"], as_index=False)
        .agg(
            date_count=("rank_ic", "size"),
            mean_rank_ic=("rank_ic", "mean"),
            positive_rank_ic_rate=("rank_ic", lambda x: float((x.dropna() > 0).mean()) if len(x.dropna()) else np.nan),
            rank_ic_ir=("rank_ic", ir),
            mean_asset_count=("asset_count", "mean"),
        )
        .sort_values(["horizon", "mean_rank_ic"], ascending=[True, False])
    )
    return by_date, summary


def standardize_fit(x: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    mean = x.mean()
    std = x.std(ddof=0).replace(0.0, 1.0).fillna(1.0)
    return mean, std


def design_matrix(frame: pd.DataFrame, feature_cols: list[str], mean: pd.Series, std: pd.Series) -> np.ndarray:
    values = frame[feature_cols].astype(float)
    z = ((values - mean) / std).replace([np.inf, -np.inf], 0.0).fillna(0.0)
    return np.column_stack([np.ones(len(z)), z.to_numpy(dtype=float)])


def fit_ridge(x: np.ndarray, y: np.ndarray, alpha: float) -> np.ndarray:
    penalty = np.eye(x.shape[1])
    penalty[0, 0] = 0.0
    lhs = x.T @ x + alpha * penalty
    rhs = x.T @ y
    try:
        return np.linalg.solve(lhs, rhs)
    except np.linalg.LinAlgError:
        return np.linalg.pinv(lhs) @ rhs


def add_theme_dummies(features: pd.DataFrame, dummy_cols: list[str] | None = None) -> tuple[pd.DataFrame, list[str]]:
    frame = features.copy()
    if "theme_group" not in frame.columns:
        return frame, dummy_cols or []
    dummies = pd.get_dummies(frame["theme_group"].fillna("unknown"), prefix="theme", dtype=float)
    if dummy_cols is None:
        dummy_cols = sorted(dummies.columns)
    for col in dummy_cols:
        if col not in dummies.columns:
            dummies[col] = 0.0
    frame = pd.concat([frame.reset_index(drop=True), dummies[dummy_cols].reset_index(drop=True)], axis=1)
    return frame, dummy_cols


def choose_alpha(
    train: pd.DataFrame,
    val: pd.DataFrame,
    feature_cols: list[str],
    target_col: str,
    alphas: list[float],
    min_assets: int,
) -> tuple[float, pd.DataFrame]:
    rows = []
    mean, std = standardize_fit(train[feature_cols])
    x_train = design_matrix(train, feature_cols, mean, std)
    y_train = train["train_target"].to_numpy(dtype=float)
    x_val = design_matrix(val, feature_cols, mean, std)
    for alpha in alphas:
        coef = fit_ridge(x_train, y_train, alpha)
        pred = x_val @ coef
        scored = val[["symbol", "date", target_col]].copy()
        scored = scored.rename(columns={target_col: "true_return"})
        scored["pred_score"] = pred
        scored["horizon"] = int(target_col.split("_")[-1])
        scored["model"] = "p55_etf_rank_adapter"
        by_date, summary = summarize_rankic(scored, min_assets=min_assets)
        mean_rank_ic = float(summary["mean_rank_ic"].iloc[0]) if not summary.empty else float("nan")
        rows.append({"alpha": alpha, "val_mean_rank_ic": mean_rank_ic, "val_date_count": len(by_date)})
    grid = pd.DataFrame(rows).sort_values("val_mean_rank_ic", ascending=False, na_position="last")
    best_alpha = float(grid.iloc[0]["alpha"])
    return best_alpha, grid


def train_score_horizon(
    features: pd.DataFrame,
    feature_cols: list[str],
    horizon: int,
    alphas: list[float],
    min_assets: int,
    purged_embargo: bool,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    target_col = f"target_return_{horizon}"
    data = features.dropna(subset=feature_cols + [target_col]).copy()
    if purged_embargo:
        data = apply_horizon_purge(data, horizon)
    data = add_train_target(data, target_col)
    train = data[data["split"] == "train"].copy()
    val = data[data["split"] == "val"].copy()
    test = data[data["split"] == "test"].copy()
    if train.empty or val.empty or test.empty:
        raise RuntimeError(f"empty split for horizon {horizon}")

    alpha, grid = choose_alpha(train, val, feature_cols, target_col, alphas, min_assets)
    fit = data[data["split"].isin(["train", "val"])].copy()
    mean, std = standardize_fit(fit[feature_cols])
    coef = fit_ridge(
        design_matrix(fit, feature_cols, mean, std),
        fit["train_target"].to_numpy(dtype=float),
        alpha,
    )
    pred = design_matrix(test, feature_cols, mean, std) @ coef
    directions = test[["symbol", "date", "split", "theme_group", target_col]].copy()
    directions = directions.rename(columns={target_col: "true_return"})
    directions["horizon"] = horizon
    directions["model"] = "p55_etf_rank_adapter"
    directions["pred_score"] = pred

    baseline_frames = [directions]
    baseline_specs = [
        ("reversal_20", "return_mean_20", -1.0),
        ("momentum_20", "return_mean_20", 1.0),
        ("low_vol_20", "realized_vol_20", -1.0),
        ("trend_strength_20", "kline_trend_strength_20", 1.0),
    ]
    for model, col, sign in baseline_specs:
        if col not in test.columns:
            continue
        part = test[["symbol", "date", "split", "theme_group", target_col, col]].copy()
        part = part.rename(columns={target_col: "true_return", col: "pred_score"})
        part["pred_score"] = sign * pd.to_numeric(part["pred_score"], errors="coerce")
        part["horizon"] = horizon
        part["model"] = model
        baseline_frames.append(part[["symbol", "date", "split", "theme_group", "true_return", "horizon", "model", "pred_score"]])

    all_directions = pd.concat(baseline_frames, ignore_index=True)
    coef_frame = pd.DataFrame({"horizon": horizon, "feature": ["intercept"] + feature_cols, "coefficient": coef})
    grid["horizon"] = horizon
    grid["selected_alpha"] = alpha
    return all_directions, grid, coef_frame


def build_latest_features(raw_path: Path, etf_symbols: list[str], horizons: list[int]) -> pd.DataFrame:
    ohlcv = pd.read_csv(raw_path)
    ohlcv = ohlcv[ohlcv["symbol"].isin(etf_symbols)].copy()
    if ohlcv.empty:
        raise RuntimeError("No ETF rows in latest OHLCV file")
    features = build_financial_features(
        ohlcv,
        horizons=sorted(set(horizons + [1, 5, 20, 30])),
        market_symbols=etf_symbols,
        train_end="2021-12-31",
        val_end="2023-12-31",
    )
    return features


def latest_rows(features: pd.DataFrame, feature_cols: list[str]) -> pd.DataFrame:
    rows = []
    for _, group in features.sort_values("date").groupby("symbol", sort=True):
        usable = group.dropna(subset=feature_cols)
        if usable.empty:
            continue
        rows.append(usable.iloc[-1])
    return pd.DataFrame(rows).reset_index(drop=True)


def fit_deployment_model(features: pd.DataFrame, feature_cols: list[str], horizon: int, alpha: float) -> tuple[pd.Series, pd.Series, np.ndarray]:
    target_col = f"target_return_{horizon}"
    data = features.dropna(subset=feature_cols + [target_col]).copy()
    data = add_train_target(data, target_col)
    fit = data[data["split"].isin(["train", "val", "test"])].copy()
    mean, std = standardize_fit(fit[feature_cols])
    coef = fit_ridge(design_matrix(fit, feature_cols, mean, std), fit["train_target"].to_numpy(dtype=float), alpha)
    return mean, std, coef


def score_latest(
    train_features: pd.DataFrame,
    latest_features: pd.DataFrame,
    feature_cols: list[str],
    grids: pd.DataFrame,
    horizons: list[int],
    prefix: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    latest = latest_rows(latest_features, feature_cols)
    display_cols = [
        "symbol",
        "symbol_name",
        "date",
        "etf_theme",
        "theme_group",
        "close",
        "volume",
        "return_mean_20",
        "realized_vol_20",
        "kline_atr_14",
    ]
    latest_cols = list(dict.fromkeys(display_cols + feature_cols))
    latest = latest[latest_cols].copy()
    latest = latest.drop_duplicates("symbol").reset_index(drop=True)
    score_frames = []
    for horizon in horizons:
        grid_h = grids[grids["horizon"] == horizon].sort_values("val_mean_rank_ic", ascending=False)
        alpha = float(grid_h.iloc[0]["alpha"])
        mean, std, coef = fit_deployment_model(train_features, feature_cols, horizon, alpha)
        pred = design_matrix(latest, feature_cols, mean, std) @ coef
        scored = latest[
            ["symbol", "symbol_name", "date", "etf_theme", "theme_group", "close", "volume", "return_mean_20", "realized_vol_20", "kline_atr_14"]
        ].copy()
        scored = scored.rename(columns={"date": "as_of_date"})
        scored["horizon"] = horizon
        scored["alpha"] = alpha
        scored["pred_score"] = pred
        scored["rank"] = scored["pred_score"].rank(ascending=False, method="min").astype(int)
        scored["percentile"] = 1.0 - (scored["rank"] - 1.0) / max(len(scored) - 1, 1)
        scored = scored.sort_values(["rank", "symbol"]).reset_index(drop=True)
        out_path = SCORES_DIR / f"{prefix}_latest_h{horizon}_scores.csv"
        scored.to_csv(out_path, index=False)
        score_frames.append(scored)

    combined = pd.concat(score_frames, ignore_index=True)
    rank_pivot = combined.pivot_table(index="symbol", columns="horizon", values="rank", aggfunc="first")
    score_pivot = combined.pivot_table(index="symbol", columns="horizon", values="pred_score", aggfunc="first")
    metadata = combined.sort_values("horizon").drop_duplicates("symbol")[
        ["symbol", "symbol_name", "as_of_date", "etf_theme", "theme_group", "close", "volume", "return_mean_20", "realized_vol_20", "kline_atr_14"]
    ]
    consensus = metadata.set_index("symbol").join(rank_pivot.add_prefix("rank_h")).join(score_pivot.add_prefix("score_h")).reset_index()
    for horizon in horizons:
        consensus[f"centered_rank_h{horizon}"] = 0.5 - (consensus[f"rank_h{horizon}"] - 1.0) / max(len(consensus) - 1, 1)
    consensus["consensus_score"] = consensus[[f"centered_rank_h{h}" for h in horizons]].mean(axis=1)
    consensus["consensus_rank"] = consensus["consensus_score"].rank(ascending=False, method="min").astype(int)
    consensus["risk_flag"] = "normal"
    consensus.loc[consensus["realized_vol_20"] > consensus["realized_vol_20"].quantile(0.85), "risk_flag"] = "high_volatility"
    consensus.loc[consensus["return_mean_20"] < consensus["return_mean_20"].quantile(0.15), "risk_flag"] = "recent_weakness"
    consensus = consensus.sort_values(["consensus_rank", "symbol"]).reset_index(drop=True)
    consensus_path = SCORES_DIR / f"{prefix}_latest_consensus_scores.csv"
    consensus.to_csv(consensus_path, index=False)
    return combined, consensus


def write_report(
    path: Path,
    summary: pd.DataFrame,
    grid: pd.DataFrame,
    consensus: pd.DataFrame,
    symbol_count: int,
    protocol_label: str,
) -> None:
    lines = [
        "# P55 ETF-specific Watchlist Scorer",
        "",
        "P55 fills the P54 coverage gap for ETF/fund symbols in the user's watchlist. It is a lightweight ETF-specific rank adapter trained on yfinance ETF/fund K-line features, not a full P53 token-model retraining.",
        "",
        "## Coverage",
        "",
        f"- ETF/fund symbols covered: {symbol_count}",
        f"- Latest scored symbols: {len(consensus)}",
        f"- Coarse ETF theme groups: {consensus['theme_group'].nunique()}",
        f"- Evaluation protocol: {protocol_label}",
        "",
        "## Test RankIC",
        "",
        "| horizon | model | dates | RankIC | positive | IR | assets/date |",
        "|---:|---|---:|---:|---:|---:|---:|",
    ]
    for row in summary.to_dict("records"):
        lines.append(
            f"| h{int(row['horizon'])} | {row['model']} | {int(row['date_count'])} | {fmt(row['mean_rank_ic'])} | {pct(row['positive_rank_ic_rate'])} | {fmt(row['rank_ic_ir'])} | {fmt(row['mean_asset_count'], 2)} |"
        )
    lines.extend(["", "## Selected Alpha", "", "| horizon | alpha | validation RankIC | validation dates |", "|---:|---:|---:|---:|"])
    for horizon, group in grid.groupby("horizon", sort=True):
        best = group.sort_values("val_mean_rank_ic", ascending=False).iloc[0]
        lines.append(
            f"| h{int(horizon)} | {fmt(best['alpha'])} | {fmt(best['val_mean_rank_ic'])} | {int(best['val_date_count'])} |"
        )
    lines.extend(
        [
            "",
            "## Latest ETF Consensus Top 12",
            "",
            "| rank | symbol | name | fine theme | coarse theme | as-of | score | h5 | h20 | h30 | risk |",
            "|---:|---|---|---|---|---|---:|---:|---:|---:|---|",
        ]
    )
    for row in consensus.head(12).to_dict("records"):
        lines.append(
            f"| {int(row['consensus_rank'])} | {row['symbol']} | {row['symbol_name']} | {row['etf_theme']} | {row['theme_group']} | {row['as_of_date']} | {fmt(row['consensus_score'])} | {int(row['rank_h5']) if not pd.isna(row.get('rank_h5')) else 'n/a'} | {int(row['rank_h20']) if not pd.isna(row.get('rank_h20')) else 'n/a'} | {int(row['rank_h30']) if not pd.isna(row.get('rank_h30')) else 'n/a'} | {row['risk_flag']} |"
        )
    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "- P55 should be read as a coverage and deployment-layer improvement: it gives ETF/fund symbols their own historical model instead of forcing stock-only P54 scores onto them.",
            "- If the ETF adapter underperforms simple reversal/momentum baselines on a horizon, that horizon should be treated as diagnostic rather than a recommendation signal.",
            "- The latest scores are research candidates, not investment advice; P39b-style realized-return backfill is still needed after future dates arrive.",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    SCORES_DIR.mkdir(parents=True, exist_ok=True)
    prefix = args.output_prefix
    protocol_label = "purged_embargo_split" if args.purged_embargo else "standard_split"

    features = pd.read_csv(args.train_features)
    features["date"] = pd.to_datetime(features["date"]).dt.strftime("%Y-%m-%d")
    metadata = load_etf_metadata(Path(args.universe_config))
    features = apply_etf_metadata(features, metadata)
    features, dummy_cols = add_theme_dummies(features)
    base_cols = [col for col in finlite_feature_columns() if col in features.columns]
    feature_cols = base_cols + dummy_cols
    etf_symbols = sorted(features["symbol"].unique())

    direction_frames = []
    grid_frames = []
    coef_frames = []
    for horizon in args.horizons:
        directions, grid, coef = train_score_horizon(features, feature_cols, horizon, args.alphas, args.min_assets, args.purged_embargo)
        direction_frames.append(directions)
        grid_frames.append(grid)
        coef_frames.append(coef)

    directions_all = pd.concat(direction_frames, ignore_index=True)
    by_date, summary = summarize_rankic(directions_all, min_assets=args.min_assets)
    grid_all = pd.concat(grid_frames, ignore_index=True)
    coef_all = pd.concat(coef_frames, ignore_index=True)

    latest_features = build_latest_features(Path(args.latest_ohlcv), etf_symbols, args.horizons)
    latest_features = apply_etf_metadata(latest_features, metadata)
    latest_features, _ = add_theme_dummies(latest_features, dummy_cols=dummy_cols)
    _, consensus = score_latest(features, latest_features, feature_cols, grid_all, args.horizons, prefix)

    directions_all.to_csv(METRICS_DIR / f"{prefix}_directions.csv", index=False)
    by_date.to_csv(METRICS_DIR / f"{prefix}_rankic_by_date.csv", index=False)
    summary.to_csv(METRICS_DIR / f"{prefix}_rankic_summary.csv", index=False)
    grid_all.to_csv(METRICS_DIR / f"{prefix}_alpha_grid.csv", index=False)
    coef_all.to_csv(METRICS_DIR / f"{prefix}_coefficients.csv", index=False)
    write_report(METRICS_DIR / f"{prefix}_report.md", summary, grid_all, consensus, len(etf_symbols), protocol_label)
    print(f"wrote {METRICS_DIR / f'{prefix}_report.md'}")
    print(f"wrote {SCORES_DIR / f'{prefix}_latest_consensus_scores.csv'}")


if __name__ == "__main__":
    main()
