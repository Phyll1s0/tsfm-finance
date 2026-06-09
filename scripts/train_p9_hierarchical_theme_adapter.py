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
    load_manifest,
    safe_markdown_table,
)
from train_regime_gated_residual_adapter import filter_universe
from tsfm_finance.data.features import build_financial_features, finlite_feature_columns


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="P9 hierarchical ETF theme-aware adapter: theme selection + within-theme ranking."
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
    parser.add_argument("--theme-weights", type=float, nargs="+", default=[0.0, 0.1, 0.25, 0.4, 0.5, 0.6, 0.75, 0.9, 1.0])
    parser.add_argument("--selection-mode", choices=["raw", "neutral", "balanced"], default="balanced")
    parser.add_argument("--min-assets", type=int, default=8)
    parser.add_argument("--min-theme-assets", type=int, default=2)
    parser.add_argument("--min-themes", type=int, default=4)
    parser.add_argument("--long-short-fraction", type=float, default=0.2)
    parser.add_argument("--output-prefix", default="p9_hierarchical_theme_adapter")
    parser.add_argument("--quiet", action="store_true")
    return parser.parse_args()


def coarse_theme_bucket(theme: str, baskets: str = "") -> str:
    theme = str(theme or "").lower()
    baskets = str(baskets or "").lower()
    if any(item in theme for item in ["medical", "healthcare"]):
        if theme.startswith("us_"):
            return "us_sector_rotation"
        return "healthcare"
    if any(
        item in theme
        for item in [
            "star_ai",
            "cloud",
            "intelligent_manufacturing",
            "robotics",
            "semiconductor",
            "communication_equipment",
            "star50",
            "chinext",
            "technology_sector",
            "robotics_ai",
            "ai_technology",
        ]
    ) or "personal_ai_etf" in baskets:
        return "ai_tech"
    if any(item in theme for item in ["nasdaq", "hk_internet", "hk_tech", "game", "innovation_growth"]):
        return "global_growth"
    if any(item in theme for item in ["csi300", "csi_a500", "shanghai_composite", "szse50", "small_cap"]):
        return "broad_beta"
    if any(item in theme for item in ["broad_beta", "s&p500"]):
        return "broad_beta"
    if any(item in theme for item in ["gold", "treasury_bond"]):
        return "defensive_assets"
    if any(
        item in theme
        for item in [
            "financials_sector",
            "energy_sector",
            "industrials_sector",
            "consumer_discretionary_sector",
            "consumer_staples_sector",
            "utilities_sector",
        ]
    ):
        return "us_sector_rotation"
    if "securities" in theme:
        return "financials"
    if any(item in theme for item in ["green_energy", "ev_battery"]):
        return "green_energy_ev"
    if any(item in theme for item in ["aerospace", "military"]):
        return "defense_aerospace"
    if any(item in theme for item in ["nonferrous", "rare_earth", "gold", "oil_gas", "chemical"]):
        return "cyclical_resources"
    return "other_theme"


def attach_theme_buckets(features: pd.DataFrame, manifest: pd.DataFrame) -> pd.DataFrame:
    meta = manifest[["symbol", "name", "theme", "baskets"]].drop_duplicates("symbol").copy()
    meta["theme_bucket"] = [
        coarse_theme_bucket(theme, baskets)
        for theme, baskets in zip(meta["theme"].fillna(""), meta["baskets"].fillna(""))
    ]
    out = features.merge(meta, on="symbol", how="left")
    out["theme_bucket"] = out["theme_bucket"].fillna("unknown_theme")
    return out


def add_target_end_dates(features: pd.DataFrame, horizons: list[int]) -> pd.DataFrame:
    out = features.sort_values(["symbol", "date"]).copy()
    grouped = out.groupby("symbol", sort=False)
    for horizon in horizons:
        out[f"target_end_date_{horizon}"] = grouped["date"].shift(-int(horizon))
    return out


def add_hierarchical_targets(features: pd.DataFrame, horizons: list[int]) -> pd.DataFrame:
    out = features.copy()
    for horizon in horizons:
        target_col = f"target_return_{horizon}"
        out[f"asset_train_target_{horizon}"] = out[target_col] - out.groupby("date")[target_col].transform("mean")
        theme_mean = out.groupby(["date", "theme_bucket"])[target_col].transform("mean")
        out[f"theme_mean_target_{horizon}"] = theme_mean
        out[f"within_target_{horizon}"] = out[target_col] - theme_mean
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
    asset_col = f"asset_train_target_{horizon}"
    theme_col = f"theme_mean_target_{horizon}"
    within_col = f"within_target_{horizon}"
    end_col = f"target_end_date_{horizon}"
    needed = feature_cols + [target_col, asset_col, theme_col, within_col, end_col, "theme_bucket"]
    data = features.dropna(subset=needed).copy()
    data = data.rename(
        columns={
            target_col: "target",
            asset_col: "asset_train_target",
            theme_col: "theme_mean_target",
            within_col: "within_target",
            end_col: "target_end_date",
        }
    )
    if protocol == "plain":
        return data
    if protocol != "purged_embargo":
        raise ValueError(f"unknown protocol: {protocol}")
    train_end_ts = pd.Timestamp(train_end)
    val_end_ts = pd.Timestamp(val_end)
    keep = pd.Series(True, index=data.index)
    is_train = data["split"] == "train"
    is_val = data["split"] == "val"
    is_test = data["split"] == "test"
    keep.loc[is_train] = data.loc[is_train, "target_end_date"] <= train_end_ts
    keep.loc[is_val] = data.loc[is_val, "target_end_date"] <= val_end_ts
    if is_test.any():
        test_dates = pd.Series(sorted(data.loc[is_test, "date"].dropna().unique()))
        embargo_dates = set(test_dates.iloc[: int(horizon)].tolist())
        keep.loc[is_test] = ~data.loc[is_test, "date"].isin(embargo_dates)
    return data[keep].copy()


def fit_ridge(frame: pd.DataFrame, feature_cols: list[str], target_col: str, alpha: float):
    model = make_pipeline(StandardScaler(), Ridge(alpha=alpha))
    model.fit(frame[feature_cols], frame[target_col])
    return model


def rank_ic(frame: pd.DataFrame, true_col: str, pred_col: str) -> float:
    clean = frame.dropna(subset=[true_col, pred_col])
    if clean[true_col].nunique(dropna=True) < 2 or clean[pred_col].nunique(dropna=True) < 2:
        return float("nan")
    return float(clean[true_col].rank(method="average").corr(clean[pred_col].rank(method="average")))


def directional_accuracy(frame: pd.DataFrame, true_col: str, pred_col: str) -> float:
    clean = frame.dropna(subset=[true_col, pred_col])
    clean = clean[(clean[true_col] != 0) & (clean[pred_col] != 0)]
    if clean.empty:
        return float("nan")
    return float((np.sign(clean[true_col]) == np.sign(clean[pred_col])).mean())


def long_short_spread(frame: pd.DataFrame, true_col: str, pred_col: str, fraction: float) -> dict[str, float]:
    clean = frame.dropna(subset=[true_col, pred_col]).copy()
    if clean[pred_col].nunique(dropna=True) < 2:
        return {
            "side_count": 0,
            "top_mean_true_return": float("nan"),
            "bottom_mean_true_return": float("nan"),
            "long_short_spread": float("nan"),
        }
    ordered = clean.sort_values(pred_col, ascending=False)
    side_count = max(1, int(np.floor(len(ordered) * fraction)))
    top = ordered.head(side_count)
    bottom = ordered.tail(side_count)
    return {
        "side_count": side_count,
        "top_mean_true_return": float(top[true_col].mean()),
        "bottom_mean_true_return": float(bottom[true_col].mean()),
        "long_short_spread": float(top[true_col].mean() - bottom[true_col].mean()),
    }


def window_rows(
    directions: pd.DataFrame,
    metric: str,
    true_col: str,
    pred_col: str,
    min_assets: int,
    min_themes: int,
    long_short_fraction: float,
) -> pd.DataFrame:
    rows: list[dict] = []
    for (protocol, model, horizon, date), frame in directions.groupby(
        ["protocol", "model", "horizon", "origin_date"], sort=False
    ):
        clean = frame.dropna(subset=[true_col, pred_col]).drop_duplicates("symbol", keep="last")
        asset_count = len(clean)
        theme_count = clean["theme_bucket"].nunique()
        if asset_count < min_assets or theme_count < min_themes:
            continue
        spread = long_short_spread(clean, true_col, pred_col, long_short_fraction)
        rows.append(
            {
                "protocol": protocol,
                "model": model,
                "horizon": int(horizon),
                "origin_date": date,
                "metric": metric,
                "asset_count": asset_count,
                "theme_count": theme_count,
                "rank_ic": rank_ic(clean, true_col, pred_col),
                "directional_accuracy": directional_accuracy(clean, true_col, pred_col),
                **spread,
            }
        )
    return pd.DataFrame(rows)


def evaluation_rows(
    directions: pd.DataFrame,
    min_assets: int,
    min_theme_assets: int,
    min_themes: int,
    long_short_fraction: float,
) -> pd.DataFrame:
    data = directions.copy()
    group = ["protocol", "model", "horizon", "origin_date", "theme_bucket"]
    theme_count = data.groupby(group)["symbol"].transform("count")
    data["theme_asset_count"] = theme_count
    for col in ["true_return", "pred_return"]:
        mean_col = data.groupby(group)[col].transform("mean")
        data[f"{col}_theme_neutral"] = data[col] - mean_col
        data.loc[theme_count < min_theme_assets, f"{col}_theme_neutral"] = np.nan
    raw = window_rows(
        data,
        "raw_asset",
        "true_return",
        "pred_return",
        min_assets,
        min_themes,
        long_short_fraction,
    )
    neutral = window_rows(
        data,
        "theme_neutral_asset",
        "true_return_theme_neutral",
        "pred_return_theme_neutral",
        min_assets,
        min_themes,
        long_short_fraction,
    )
    theme = (
        data.groupby(group, sort=False)
        .agg(
            theme_asset_count=("symbol", "nunique"),
            true_return=("true_return", "mean"),
            pred_return=("pred_return", "mean"),
        )
        .reset_index()
    )
    theme = theme[theme["theme_asset_count"] >= min_theme_assets].copy()
    theme_rows = []
    for (protocol, model, horizon, date), frame in theme.groupby(["protocol", "model", "horizon", "origin_date"], sort=False):
        if len(frame) < min_themes:
            continue
        spread = long_short_spread(frame, "true_return", "pred_return", long_short_fraction)
        theme_rows.append(
            {
                "protocol": protocol,
                "model": model,
                "horizon": int(horizon),
                "origin_date": date,
                "metric": "theme_selection",
                "asset_count": int(frame["theme_asset_count"].sum()),
                "theme_count": len(frame),
                "rank_ic": rank_ic(frame, "true_return", "pred_return"),
                "directional_accuracy": directional_accuracy(frame, "true_return", "pred_return"),
                **spread,
            }
        )
    return pd.concat([raw, neutral, pd.DataFrame(theme_rows)], ignore_index=True)


def summarize_rows(rows: pd.DataFrame) -> pd.DataFrame:
    if rows.empty:
        return pd.DataFrame()

    def information_ratio(values: pd.Series) -> float:
        clean = values.dropna()
        std = clean.std(ddof=1)
        if clean.empty or pd.isna(std) or std == 0:
            return float("nan")
        return float(clean.mean() / std)

    return (
        rows.groupby(["protocol", "model", "horizon", "metric"], as_index=False)
        .agg(
            window_count=("rank_ic", "size"),
            valid_rank_ic_count=("rank_ic", "count"),
            mean_rank_ic=("rank_ic", "mean"),
            median_rank_ic=("rank_ic", "median"),
            positive_rank_ic_rate=("rank_ic", lambda x: float((x.dropna() > 0).mean()) if len(x.dropna()) else np.nan),
            rank_ic_ir=("rank_ic", information_ratio),
            mean_long_short_spread=("long_short_spread", "mean"),
            mean_directional_accuracy=("directional_accuracy", "mean"),
            mean_asset_count=("asset_count", "mean"),
            mean_theme_count=("theme_count", "mean"),
        )
        .sort_values(["protocol", "horizon", "metric", "mean_rank_ic"], ascending=[True, True, True, False])
    )


def retention_summary(summary: pd.DataFrame) -> pd.DataFrame:
    if summary.empty:
        return pd.DataFrame()
    pivot = summary.pivot_table(
        index=["protocol", "model", "horizon"],
        columns="metric",
        values="mean_rank_ic",
        aggfunc="first",
    ).reset_index()
    for col in ["raw_asset", "theme_neutral_asset", "theme_selection"]:
        if col not in pivot.columns:
            pivot[col] = np.nan
    pivot["neutral_minus_raw"] = pivot["theme_neutral_asset"] - pivot["raw_asset"]
    pivot["neutral_retention"] = np.where(
        pivot["raw_asset"].abs() > 1e-12,
        pivot["theme_neutral_asset"] / pivot["raw_asset"],
        np.nan,
    )
    return pivot.sort_values(["protocol", "horizon", "raw_asset"], ascending=[True, True, False])


def score_metric(summary: pd.DataFrame, model: str, metric: str) -> float:
    row = summary[(summary["model"] == model) & (summary["metric"] == metric)]
    if row.empty:
        return float("nan")
    return float(row.iloc[0]["mean_rank_ic"])


def selection_score(summary: pd.DataFrame, model: str, mode: str) -> float:
    raw = score_metric(summary, model, "raw_asset")
    neutral = score_metric(summary, model, "theme_neutral_asset")
    if mode == "raw":
        return raw
    if mode == "neutral":
        return neutral
    values = [value for value in [raw, neutral] if pd.notna(value)]
    return float(np.mean(values)) if values else float("nan")


def direction_frame(
    frame: pd.DataFrame,
    pred: np.ndarray,
    model: str,
    horizon: int,
    protocol: str,
    theme_component: np.ndarray | None = None,
    within_component: np.ndarray | None = None,
) -> pd.DataFrame:
    out = frame[["symbol", "date", "target", "theme_bucket"]].copy()
    out = out.rename(columns={"date": "origin_date", "target": "true_return"})
    out["model"] = model
    out["horizon"] = int(horizon)
    out["pred_return"] = np.asarray(pred, dtype=float)
    out["direction_correct"] = np.where(
        out["pred_return"] != 0,
        np.sign(out["true_return"]) == np.sign(out["pred_return"]),
        np.nan,
    )
    out["residual_active"] = False
    out["split"] = frame["split"].to_numpy()
    out["protocol"] = protocol
    out["theme_component"] = np.asarray(theme_component, dtype=float) if theme_component is not None else np.nan
    out["within_component"] = np.asarray(within_component, dtype=float) if within_component is not None else np.nan
    return out[
        [
            "split",
            "protocol",
            "symbol",
            "theme_bucket",
            "origin_date",
            "model",
            "horizon",
            "true_return",
            "pred_return",
            "theme_component",
            "within_component",
            "direction_correct",
            "residual_active",
        ]
    ]


def date_zscore(frame: pd.DataFrame, values: np.ndarray) -> np.ndarray:
    temp = pd.DataFrame({"date": frame["date"].to_numpy(), "value": np.asarray(values, dtype=float)})
    mean = temp.groupby("date")["value"].transform("mean")
    std = temp.groupby("date")["value"].transform(lambda x: x.std(ddof=0)).replace(0, np.nan)
    return ((temp["value"] - mean) / std).fillna(0.0).to_numpy(dtype=float)


def theme_aggregate_frame(frame: pd.DataFrame, feature_cols: list[str], min_theme_assets: int) -> tuple[pd.DataFrame, list[str]]:
    agg = {col: "mean" for col in feature_cols}
    agg["target"] = "mean"
    agg["symbol"] = "nunique"
    theme = frame.groupby(["split", "date", "theme_bucket"], as_index=False).agg(agg)
    theme = theme.rename(columns={"symbol": "asset_count"})
    theme = theme[theme["asset_count"] >= min_theme_assets].copy()
    feature_renames = {col: f"theme_mean__{col}" for col in feature_cols}
    theme = theme.rename(columns=feature_renames)
    theme_cols = list(feature_renames.values())
    theme["theme_train_target"] = theme["target"] - theme.groupby("date")["target"].transform("mean")
    return theme.dropna(subset=theme_cols + ["theme_train_target", "target"]).copy(), theme_cols


def neutral_asset_frame(frame: pd.DataFrame, feature_cols: list[str], min_theme_assets: int) -> tuple[pd.DataFrame, list[str]]:
    out = frame.copy()
    group = ["date", "theme_bucket"]
    counts = out.groupby(group)["symbol"].transform("count")
    means = out.groupby(group)[feature_cols].transform("mean")
    neutral = out[feature_cols] - means
    neutral_cols = [f"within__{col}" for col in feature_cols]
    neutral.columns = neutral_cols
    out = pd.concat([out.reset_index(drop=True), neutral.reset_index(drop=True)], axis=1)
    out.loc[counts.to_numpy() < min_theme_assets, neutral_cols] = np.nan
    return out.dropna(subset=neutral_cols + ["within_target"]).copy(), neutral_cols


def theme_directions(theme: pd.DataFrame, pred: np.ndarray, model: str, horizon: int, protocol: str) -> pd.DataFrame:
    out = pd.DataFrame(
        {
            "split": theme["split"].to_numpy(),
            "protocol": protocol,
            "symbol": theme["theme_bucket"].to_numpy(),
            "theme_bucket": theme["theme_bucket"].to_numpy(),
            "origin_date": theme["date"].to_numpy(),
            "model": model,
            "horizon": int(horizon),
            "true_return": theme["target"].to_numpy(dtype=float),
            "pred_return": np.asarray(pred, dtype=float),
            "theme_component": np.asarray(pred, dtype=float),
            "within_component": np.nan,
            "direction_correct": np.nan,
            "residual_active": False,
        }
    )
    return out


def fit_select_asset_model(
    train: pd.DataFrame,
    val: pd.DataFrame,
    train_val: pd.DataFrame,
    test: pd.DataFrame,
    feature_cols: list[str],
    target_col: str,
    alphas: list[float],
    horizon: int,
    protocol: str,
    model_stem: str,
    selection_metric: str,
    args: argparse.Namespace,
) -> tuple[np.ndarray, float]:
    best_alpha = alphas[0]
    best_score = float("-inf")
    for alpha in alphas:
        model = fit_ridge(train, feature_cols, target_col, alpha)
        pred = model.predict(val[feature_cols])
        dirs = direction_frame(val, pred, f"h{horizon}_{protocol}_{model_stem}_val", horizon, protocol)
        rows = evaluation_rows(dirs, args.min_assets, args.min_theme_assets, args.min_themes, args.long_short_fraction)
        summary = summarize_rows(rows)
        score = score_metric(summary, f"h{horizon}_{protocol}_{model_stem}_val", selection_metric)
        if pd.notna(score) and score > best_score:
            best_alpha = alpha
            best_score = score
    final = fit_ridge(train_val, feature_cols, target_col, best_alpha)
    return final.predict(test[feature_cols]), best_alpha


def select_theme_alpha(
    train: pd.DataFrame,
    val: pd.DataFrame,
    feature_cols: list[str],
    alphas: list[float],
    horizon: int,
    protocol: str,
    args: argparse.Namespace,
) -> float:
    best_alpha = alphas[0]
    best_score = float("-inf")
    for alpha in alphas:
        model = fit_ridge(train, feature_cols, "theme_train_target", alpha)
        pred = model.predict(val[feature_cols])
        dirs = theme_directions(val, pred, f"h{horizon}_{protocol}_theme_selector_val", horizon, protocol)
        rows = evaluation_rows(dirs, args.min_themes, 1, args.min_themes, args.long_short_fraction)
        summary = summarize_rows(rows)
        score = score_metric(summary, f"h{horizon}_{protocol}_theme_selector_val", "raw_asset")
        if pd.notna(score) and score > best_score:
            best_alpha = alpha
            best_score = score
    return best_alpha


def broadcast_theme_prediction(asset_frame: pd.DataFrame, theme_frame: pd.DataFrame, theme_pred: np.ndarray) -> np.ndarray:
    theme_scores = theme_frame[["date", "theme_bucket"]].copy()
    theme_scores["theme_pred"] = np.asarray(theme_pred, dtype=float)
    merged = asset_frame[["date", "theme_bucket"]].merge(theme_scores, on=["date", "theme_bucket"], how="left")
    return merged["theme_pred"].fillna(0.0).to_numpy(dtype=float)


def fit_components_for_split(
    train_asset: pd.DataFrame,
    train_theme: pd.DataFrame,
    eval_asset: pd.DataFrame,
    eval_theme: pd.DataFrame,
    theme_cols: list[str],
    within_cols: list[str],
    theme_alpha: float,
    within_alpha: float,
) -> tuple[np.ndarray, np.ndarray]:
    theme_model = fit_ridge(train_theme, theme_cols, "theme_train_target", theme_alpha)
    within_model = fit_ridge(train_asset, within_cols, "within_target", within_alpha)
    theme_pred = broadcast_theme_prediction(eval_asset, eval_theme, theme_model.predict(eval_theme[theme_cols]))
    within_pred = within_model.predict(eval_asset[within_cols])
    theme_z = date_zscore(eval_asset, theme_pred)
    within_z = date_zscore(eval_asset, within_pred)
    return theme_z, within_z


def theme_mean_zscore(frame: pd.DataFrame, pred: np.ndarray) -> np.ndarray:
    temp = frame[["date", "theme_bucket"]].copy()
    temp["pred"] = np.asarray(pred, dtype=float)
    temp["theme_pred"] = temp.groupby(["date", "theme_bucket"])["pred"].transform("mean")
    return date_zscore(frame, temp["theme_pred"].to_numpy(dtype=float))


def within_component_zscore(
    train_asset: pd.DataFrame,
    eval_asset: pd.DataFrame,
    within_cols: list[str],
    within_alpha: float,
) -> np.ndarray:
    model = fit_ridge(train_asset, within_cols, "within_target", within_alpha)
    pred = model.predict(eval_asset[within_cols])
    return date_zscore(eval_asset, pred)


def select_theme_weight(
    val_asset: pd.DataFrame,
    theme_z: np.ndarray,
    within_z: np.ndarray,
    horizon: int,
    protocol: str,
    args: argparse.Namespace,
) -> tuple[float, pd.DataFrame]:
    rows = []
    best_weight = args.theme_weights[0]
    best_score = float("-inf")
    for weight in args.theme_weights:
        pred = float(weight) * theme_z + (1.0 - float(weight)) * within_z
        model_name = f"h{horizon}_{protocol}_p9_hierarchical_w{weight:g}_val"
        dirs = direction_frame(val_asset, pred, model_name, horizon, protocol, theme_z, within_z)
        metric_rows = evaluation_rows(dirs, args.min_assets, args.min_theme_assets, args.min_themes, args.long_short_fraction)
        summary = summarize_rows(metric_rows)
        raw = score_metric(summary, model_name, "raw_asset")
        neutral = score_metric(summary, model_name, "theme_neutral_asset")
        theme = score_metric(summary, model_name, "theme_selection")
        score = selection_score(summary, model_name, args.selection_mode)
        rows.append(
            {
                "horizon": horizon,
                "protocol": protocol,
                "theme_weight": float(weight),
                "val_raw_rankic": raw,
                "val_theme_neutral_rankic": neutral,
                "val_theme_selection_rankic": theme,
                "selection_score": score,
            }
        )
        if pd.notna(score) and score > best_score:
            best_weight = float(weight)
            best_score = score
    return best_weight, pd.DataFrame(rows)


def evaluate_horizon_protocol(
    frame: pd.DataFrame,
    horizon: int,
    protocol: str,
    feature_cols: list[str],
    args: argparse.Namespace,
) -> tuple[list[pd.DataFrame], list[dict], pd.DataFrame]:
    train = frame[frame["split"] == "train"].copy()
    val = frame[frame["split"] == "val"].copy()
    train_val = frame[frame["split"].isin(["train", "val"])].copy()
    test = frame[frame["split"] == "test"].copy()

    theme_all, theme_cols = theme_aggregate_frame(frame, feature_cols, args.min_theme_assets)
    theme_train = theme_all[theme_all["split"] == "train"].copy()
    theme_val = theme_all[theme_all["split"] == "val"].copy()
    theme_train_val = theme_all[theme_all["split"].isin(["train", "val"])].copy()
    theme_test = theme_all[theme_all["split"] == "test"].copy()

    within_all, within_cols = neutral_asset_frame(frame, feature_cols, args.min_theme_assets)
    within_train = within_all[within_all["split"] == "train"].copy()
    within_val = within_all[within_all["split"] == "val"].copy()
    within_train_val = within_all[within_all["split"].isin(["train", "val"])].copy()
    within_test = within_all[within_all["split"] == "test"].copy()

    directions: list[pd.DataFrame] = []
    configs: list[dict] = []

    flat_pred, flat_alpha = fit_select_asset_model(
        train,
        val,
        train_val,
        test,
        feature_cols,
        "asset_train_target",
        args.alphas,
        horizon,
        protocol,
        "flat_kline_direct",
        "raw_asset",
        args,
    )
    directions.append(direction_frame(test, flat_pred, f"h{horizon}_{protocol}_flat_kline_direct", horizon, protocol))
    configs.append({"horizon": horizon, "protocol": protocol, "model": "flat_kline_direct", "alpha": flat_alpha})

    _, within_alpha = fit_select_asset_model(
        within_train,
        within_val,
        within_train_val,
        within_test,
        within_cols,
        "within_target",
        args.alphas,
        horizon,
        protocol,
        "within_ranker",
        "theme_neutral_asset",
        args,
    )

    flat_train_model = fit_ridge(train, feature_cols, "asset_train_target", flat_alpha)
    flat_final_model = fit_ridge(train_val, feature_cols, "asset_train_target", flat_alpha)
    val_flat_pred_aligned = flat_train_model.predict(within_val[feature_cols])
    test_flat_pred_aligned = flat_final_model.predict(within_test[feature_cols])
    val_theme_z = theme_mean_zscore(within_val, val_flat_pred_aligned)
    test_theme_z = theme_mean_zscore(within_test, test_flat_pred_aligned)
    val_within_z = within_component_zscore(within_train, within_val, within_cols, within_alpha)
    best_weight, weight_rows = select_theme_weight(within_val, val_theme_z, val_within_z, horizon, protocol, args)
    test_within_z = within_component_zscore(within_train_val, within_test, within_cols, within_alpha)
    hierarchical_pred = best_weight * test_theme_z + (1.0 - best_weight) * test_within_z

    directions.append(
        direction_frame(
            within_test,
            test_theme_z,
            f"h{horizon}_{protocol}_p9_theme_from_flat_only",
            horizon,
            protocol,
            theme_component=test_theme_z,
            within_component=np.zeros(len(test_theme_z)),
        )
    )
    directions.append(
        direction_frame(
            within_test,
            test_within_z,
            f"h{horizon}_{protocol}_p9_within_only",
            horizon,
            protocol,
            theme_component=np.zeros(len(test_within_z)),
            within_component=test_within_z,
        )
    )
    directions.append(
        direction_frame(
            within_test,
            hierarchical_pred,
            f"h{horizon}_{protocol}_p9_hierarchical_theme_adapter",
            horizon,
            protocol,
            theme_component=test_theme_z,
            within_component=test_within_z,
        )
    )
    configs.append(
        {
            "horizon": horizon,
            "protocol": protocol,
            "model": "p9_hierarchical_theme_adapter",
            "within_alpha": within_alpha,
            "theme_source": "flat_kline_theme_mean",
            "theme_weight": best_weight,
            "within_weight": 1.0 - best_weight,
            "selection_mode": args.selection_mode,
        }
    )
    return directions, configs, weight_rows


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
    features = attach_theme_buckets(features, manifest)
    features = add_target_end_dates(features, horizons)
    features = add_hierarchical_targets(features, horizons)
    baseline_cols = [column for column in RETURN_VOL_FEATURES if column in features.columns]
    kline_cols = [column for column in finlite_feature_columns() if column in features.columns]
    feature_cols = sorted(set(baseline_cols + kline_cols))
    if not feature_cols:
        raise SystemExit("No feature columns available.")

    all_directions: list[pd.DataFrame] = []
    all_configs: list[dict] = []
    weight_frames: list[pd.DataFrame] = []
    split_rows: list[dict] = []

    for protocol in ["plain", "purged_embargo"]:
        for horizon in horizons:
            frame = horizon_frame(features, horizon, feature_cols, protocol, args.train_end, args.val_end)
            split_rows.append(
                {
                    "horizon": horizon,
                    "protocol": protocol,
                    "train_rows": int((frame["split"] == "train").sum()),
                    "val_rows": int((frame["split"] == "val").sum()),
                    "test_rows": int((frame["split"] == "test").sum()),
                    "test_dates": int(frame.loc[frame["split"] == "test", "date"].nunique()),
                    "assets": int(frame["symbol"].nunique()),
                    "theme_buckets": int(frame["theme_bucket"].nunique()),
                }
            )
            if not args.quiet:
                print(f"[P9] protocol={protocol} horizon={horizon}", flush=True)
            dirs, configs, weights = evaluate_horizon_protocol(frame, horizon, protocol, feature_cols, args)
            all_directions.extend(dirs)
            all_configs.extend(configs)
            weight_frames.append(weights)

    directions_df = pd.concat(all_directions, ignore_index=True)
    metric_rows = evaluation_rows(
        directions_df,
        args.min_assets,
        args.min_theme_assets,
        args.min_themes,
        args.long_short_fraction,
    )
    summary = summarize_rows(metric_rows)
    retention = retention_summary(summary)
    configs = pd.DataFrame(all_configs)
    weights = pd.concat(weight_frames, ignore_index=True)
    split_summary = pd.DataFrame(split_rows)
    bucket_counts = (
        features[["symbol", "name", "theme", "theme_bucket"]]
        .drop_duplicates("symbol")
        .groupby("theme_bucket", as_index=False)
        .agg(symbol_count=("symbol", "count"), examples=("symbol", lambda values: ", ".join(sorted(values)[:5])))
        .sort_values(["symbol_count", "theme_bucket"], ascending=[False, True])
    )

    metrics_dir = PROJECT_ROOT / "results" / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    prefix = f"{args.output_prefix}_{args.universe}"
    directions_path = metrics_dir / f"{prefix}_directions.csv"
    rows_path = metrics_dir / f"{prefix}_window_rankic.csv"
    summary_path = metrics_dir / f"{prefix}_summary.csv"
    retention_path = metrics_dir / f"{prefix}_retention.csv"
    configs_path = metrics_dir / f"{prefix}_configs.csv"
    weights_path = metrics_dir / f"{prefix}_weight_sweep.csv"
    split_path = metrics_dir / f"{prefix}_split_summary.csv"
    bucket_path = metrics_dir / f"{prefix}_theme_buckets.csv"
    report_path = metrics_dir / f"{prefix}_report.md"

    directions_df.to_csv(directions_path, index=False)
    metric_rows.to_csv(rows_path, index=False)
    summary.to_csv(summary_path, index=False)
    retention.to_csv(retention_path, index=False)
    configs.to_csv(configs_path, index=False)
    weights.to_csv(weights_path, index=False)
    split_summary.to_csv(split_path, index=False)
    bucket_counts.to_csv(bucket_path, index=False)

    focus_models = retention[
        (retention["protocol"] == "purged_embargo")
        & retention["model"].str.contains("flat_kline_direct|p9_", regex=True)
    ].copy()
    focus_models = focus_models[
        [
            "protocol",
            "horizon",
            "model",
            "raw_asset",
            "theme_neutral_asset",
            "neutral_retention",
            "theme_selection",
        ]
    ].sort_values(["horizon", "raw_asset"], ascending=[True, False])
    report_lines = [
        "# P9 Hierarchical Theme-Aware Adapter",
        "",
        f"data: `{args.data}`",
        f"universe: `{args.universe}`",
        f"horizons: `{', '.join(str(item) for item in horizons)}`",
        f"selection_mode: `{args.selection_mode}`",
        "",
        "## Idea",
        "",
        "Decompose ETF ranking into theme selection and within-theme ranking:",
        "",
        "```text",
        "score = w_theme * z(theme_score) + (1 - w_theme) * z(within_theme_score)",
        "```",
        "",
        "## Theme Buckets",
        "",
        safe_markdown_table(bucket_counts),
        "",
        "## Split Summary",
        "",
        safe_markdown_table(split_summary),
        "",
        "## Purged / Embargo Focus",
        "",
        safe_markdown_table(focus_models),
        "",
        "## Selected Configs",
        "",
        safe_markdown_table(configs),
        "",
        "## Full Retention Summary",
        "",
        safe_markdown_table(retention),
        "",
        "Interpretation: research ranking output only, not investment advice.",
        "",
        f"Saved directions: `{directions_path}`",
        f"Saved window RankIC: `{rows_path}`",
        f"Saved summary: `{summary_path}`",
        f"Saved retention: `{retention_path}`",
        f"Saved configs: `{configs_path}`",
        f"Saved weight sweep: `{weights_path}`",
    ]
    report_path.write_text("\n".join(report_lines) + "\n", encoding="utf-8")

    print(focus_models.to_string(index=False))
    print(f"\nSaved report: {report_path}")
    print(f"Saved retention: {retention_path}")


if __name__ == "__main__":
    main()
