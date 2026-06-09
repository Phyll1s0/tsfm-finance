from __future__ import annotations

import argparse
import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(PROJECT_ROOT / ".cache" / "matplotlib"))

import numpy as np
import pandas as pd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="P8 ETF theme neutralization: separate within-theme ranking from theme exposure."
    )
    parser.add_argument(
        "--directions",
        default=str(
            PROJECT_ROOT
            / "results"
            / "metrics"
            / "p7_multi_horizon_adapter_personal_watchlist_etf_directions.csv"
        ),
    )
    parser.add_argument("--manifest", default=str(PROJECT_ROOT / "configs" / "stock_universes.csv"))
    parser.add_argument("--protocol", default="purged_embargo")
    parser.add_argument("--min-assets", type=int, default=8)
    parser.add_argument("--min-theme-assets", type=int, default=2)
    parser.add_argument("--min-themes", type=int, default=4)
    parser.add_argument("--long-short-fraction", type=float, default=0.2)
    parser.add_argument("--output-prefix", default="p8_etf_theme_neutralization")
    return parser.parse_args()


def load_manifest(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame(columns=["symbol", "name", "region", "theme", "baskets"])
    manifest = pd.read_csv(path)
    keep = [column for column in ["symbol", "name", "region", "theme", "baskets"] if column in manifest.columns]
    return manifest[keep].drop_duplicates("symbol")


def safe_markdown_table(frame: pd.DataFrame) -> str:
    columns = list(frame.columns)
    lines = [
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join(["---"] * len(columns)) + " |",
    ]
    for _, row in frame.iterrows():
        values: list[str] = []
        for column in columns:
            value = row[column]
            if isinstance(value, float):
                values.append("" if np.isnan(value) else f"{value:.6g}")
            else:
                values.append(str(value))
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines)


def coarse_theme_bucket(theme: str, baskets: str = "") -> str:
    theme = str(theme or "").lower()
    baskets = str(baskets or "").lower()
    if any(item in theme for item in ["medical", "healthcare"]):
        return "healthcare"
    if any(item in theme for item in ["nasdaq", "hk_internet", "hk_tech", "game"]):
        return "global_growth"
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
        ]
    ) or "personal_ai_etf" in baskets:
        return "ai_tech"
    if any(item in theme for item in ["csi300", "csi_a500", "shanghai_composite", "szse50", "small_cap"]):
        return "broad_beta"
    if any(item in theme for item in ["securities"]):
        return "financials"
    if any(item in theme for item in ["green_energy", "ev_battery"]):
        return "green_energy_ev"
    if any(item in theme for item in ["aerospace", "military"]):
        return "defense_aerospace"
    if any(item in theme for item in ["nonferrous", "rare_earth", "gold", "oil_gas", "chemical"]):
        return "cyclical_resources"
    return "other_theme"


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


def summarize_rows(rows: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    if rows.empty:
        return pd.DataFrame()

    def information_ratio(values: pd.Series) -> float:
        clean = values.dropna()
        std = clean.std(ddof=1)
        if clean.empty or pd.isna(std) or std == 0:
            return float("nan")
        return float(clean.mean() / std)

    return (
        rows.groupby(keys, as_index=False)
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
        .sort_values(keys + ["mean_rank_ic"], ascending=[True] * len(keys) + [False])
    )


def neutralized_asset_frame(frame: pd.DataFrame, min_theme_assets: int) -> pd.DataFrame:
    out = frame.copy()
    group = ["origin_date", "model", "horizon", "theme_bucket"]
    theme_count = out.groupby(group)["symbol"].transform("count")
    out["theme_asset_count"] = theme_count
    for col in ["true_return", "pred_return"]:
        mean_col = out.groupby(group)[col].transform("mean")
        out[f"{col}_theme_neutral"] = out[col] - mean_col
        out.loc[theme_count < min_theme_assets, f"{col}_theme_neutral"] = np.nan
    return out


def window_rankic_rows(
    data: pd.DataFrame,
    metric: str,
    true_col: str,
    pred_col: str,
    min_assets: int,
    min_themes: int,
    long_short_fraction: float,
) -> pd.DataFrame:
    rows: list[dict] = []
    for (model, horizon, date), frame in data.groupby(["model", "horizon", "origin_date"], sort=False):
        clean = frame.dropna(subset=[true_col, pred_col]).drop_duplicates("symbol", keep="last")
        asset_count = len(clean)
        theme_count = clean["theme_bucket"].nunique()
        if asset_count < min_assets or theme_count < min_themes:
            continue
        spread = long_short_spread(clean, true_col, pred_col, long_short_fraction)
        rows.append(
            {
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


def theme_level_rows(
    data: pd.DataFrame,
    min_theme_assets: int,
    min_themes: int,
    long_short_fraction: float,
) -> pd.DataFrame:
    rows: list[dict] = []
    grouped = data.groupby(["model", "horizon", "origin_date", "theme_bucket"], sort=False)
    theme = (
        grouped.agg(
            theme_asset_count=("symbol", "nunique"),
            true_return=("true_return", "mean"),
            pred_return=("pred_return", "mean"),
        )
        .reset_index()
    )
    theme = theme[theme["theme_asset_count"] >= min_theme_assets].copy()
    for (model, horizon, date), frame in theme.groupby(["model", "horizon", "origin_date"], sort=False):
        if len(frame) < min_themes:
            continue
        spread = long_short_spread(frame, "true_return", "pred_return", long_short_fraction)
        rows.append(
            {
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
    return pd.DataFrame(rows)


def theme_exposure_summary(data: pd.DataFrame, min_theme_assets: int) -> pd.DataFrame:
    grouped = data.groupby(["model", "horizon", "origin_date", "theme_bucket"], sort=False)
    theme = (
        grouped.agg(
            theme_asset_count=("symbol", "nunique"),
            mean_pred_return=("pred_return", "mean"),
            mean_true_return=("true_return", "mean"),
        )
        .reset_index()
    )
    theme = theme[theme["theme_asset_count"] >= min_theme_assets].copy()
    if theme.empty:
        return theme
    theme["pred_theme_rank"] = theme.groupby(["model", "horizon", "origin_date"])["mean_pred_return"].rank(
        method="average",
        ascending=False,
    )
    theme["true_theme_rank"] = theme.groupby(["model", "horizon", "origin_date"])["mean_true_return"].rank(
        method="average",
        ascending=False,
    )
    theme_count = theme.groupby(["model", "horizon", "origin_date"])["theme_bucket"].transform("count")
    theme["top_pred_theme"] = theme["pred_theme_rank"] == 1
    theme["bottom_pred_theme"] = theme["pred_theme_rank"] == theme_count
    return (
        theme.groupby(["model", "horizon", "theme_bucket"], as_index=False)
        .agg(
            window_count=("origin_date", "nunique"),
            mean_asset_count=("theme_asset_count", "mean"),
            mean_pred_return=("mean_pred_return", "mean"),
            mean_true_return=("mean_true_return", "mean"),
            mean_pred_theme_rank=("pred_theme_rank", "mean"),
            mean_true_theme_rank=("true_theme_rank", "mean"),
            top_pred_theme_rate=("top_pred_theme", "mean"),
            bottom_pred_theme_rate=("bottom_pred_theme", "mean"),
        )
        .sort_values(["model", "horizon", "mean_pred_theme_rank"])
    )


def retention_summary(summary: pd.DataFrame) -> pd.DataFrame:
    if summary.empty:
        return pd.DataFrame()
    pivot = summary.pivot_table(
        index=["model", "horizon"],
        columns="metric",
        values="mean_rank_ic",
        aggfunc="first",
    ).reset_index()
    for column in ["raw_asset", "theme_neutral_asset", "theme_selection"]:
        if column not in pivot.columns:
            pivot[column] = np.nan
    pivot["neutral_minus_raw"] = pivot["theme_neutral_asset"] - pivot["raw_asset"]
    pivot["neutral_retention"] = np.where(
        pivot["raw_asset"].abs() > 1e-12,
        pivot["theme_neutral_asset"] / pivot["raw_asset"],
        np.nan,
    )

    def label(row: pd.Series) -> str:
        raw = row["raw_asset"]
        neutral = row["theme_neutral_asset"]
        retention = row["neutral_retention"]
        if pd.isna(raw) or pd.isna(neutral):
            return "insufficient"
        if neutral <= 0:
            return "theme_dominated_or_unstable"
        if pd.notna(retention) and retention >= 0.75:
            return "strong_within_theme_signal"
        if pd.notna(retention) and retention >= 0.4:
            return "mixed_theme_and_within_theme"
        return "mostly_theme_exposure"

    pivot["interpretation"] = pivot.apply(label, axis=1)
    return pivot.sort_values(["horizon", "raw_asset"], ascending=[True, False])


def focus_models(retention: pd.DataFrame) -> pd.DataFrame:
    wanted = {
        "h5_purged_embargo_p7_shared_adapter",
        "h20_purged_embargo_single_kline_direct",
        "h20_purged_embargo_single_raw_residual",
        "h20_purged_embargo_p7_interaction_adapter",
        "h30_purged_embargo_p7_shared_adapter",
        "h30_purged_embargo_single_raw_residual",
    }
    focus = retention[retention["model"].isin(wanted)].copy()
    columns = [
        "horizon",
        "model",
        "raw_asset",
        "theme_neutral_asset",
        "neutral_minus_raw",
        "neutral_retention",
        "theme_selection",
        "interpretation",
    ]
    return focus[columns].sort_values(["horizon", "raw_asset"], ascending=[True, False])


def main() -> None:
    args = parse_args()
    directions = pd.read_csv(args.directions)
    directions["symbol"] = directions["symbol"].astype(str)
    directions["origin_date"] = pd.to_datetime(directions["origin_date"])
    directions["horizon"] = pd.to_numeric(directions["horizon"], errors="coerce").astype("Int64")
    if "protocol" in directions.columns:
        directions = directions[directions["protocol"].astype(str) == args.protocol].copy()
    if directions.empty:
        raise SystemExit(f"No directions left after protocol filter: {args.protocol}")

    manifest = load_manifest(Path(args.manifest))
    manifest["symbol"] = manifest["symbol"].astype(str)
    manifest["theme_bucket"] = [
        coarse_theme_bucket(theme, baskets)
        for theme, baskets in zip(manifest.get("theme", ""), manifest.get("baskets", ""))
    ]
    data = directions.merge(manifest[["symbol", "name", "theme", "baskets", "theme_bucket"]], on="symbol", how="left")
    data["theme_bucket"] = data["theme_bucket"].fillna("unknown_theme")
    data = data.dropna(subset=["true_return", "pred_return", "origin_date", "model", "horizon"]).copy()

    neutral = neutralized_asset_frame(data, args.min_theme_assets)
    raw_rows = window_rankic_rows(
        neutral,
        "raw_asset",
        "true_return",
        "pred_return",
        args.min_assets,
        args.min_themes,
        args.long_short_fraction,
    )
    neutral_rows = window_rankic_rows(
        neutral,
        "theme_neutral_asset",
        "true_return_theme_neutral",
        "pred_return_theme_neutral",
        args.min_assets,
        args.min_themes,
        args.long_short_fraction,
    )
    theme_rows = theme_level_rows(neutral, args.min_theme_assets, args.min_themes, args.long_short_fraction)
    all_rows = pd.concat([raw_rows, neutral_rows, theme_rows], ignore_index=True)
    summary = summarize_rows(all_rows, ["model", "horizon", "metric"])
    retention = retention_summary(summary)
    exposure = theme_exposure_summary(neutral, args.min_theme_assets)

    bucket_counts = (
        data[["symbol", "name", "theme", "theme_bucket"]]
        .drop_duplicates("symbol")
        .groupby("theme_bucket", as_index=False)
        .agg(symbol_count=("symbol", "count"), examples=("symbol", lambda values: ", ".join(sorted(values)[:5])))
        .sort_values(["symbol_count", "theme_bucket"], ascending=[False, True])
    )

    metrics_dir = PROJECT_ROOT / "results" / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    prefix = f"{args.output_prefix}_{args.protocol}"
    rows_path = metrics_dir / f"{prefix}_window_rankic.csv"
    summary_path = metrics_dir / f"{prefix}_summary.csv"
    retention_path = metrics_dir / f"{prefix}_retention.csv"
    exposure_path = metrics_dir / f"{prefix}_theme_exposure.csv"
    buckets_path = metrics_dir / f"{prefix}_theme_buckets.csv"
    report_path = metrics_dir / f"{prefix}_report.md"

    all_rows.to_csv(rows_path, index=False)
    summary.to_csv(summary_path, index=False)
    retention.to_csv(retention_path, index=False)
    exposure.to_csv(exposure_path, index=False)
    bucket_counts.to_csv(buckets_path, index=False)

    focus = focus_models(retention)
    report_lines = [
        "# P8 ETF Theme Neutralization",
        "",
        f"directions: `{args.directions}`",
        f"protocol: `{args.protocol}`",
        f"min_assets: `{args.min_assets}`",
        f"min_theme_assets: `{args.min_theme_assets}`",
        f"min_themes: `{args.min_themes}`",
        "",
        "## Theme Buckets",
        "",
        safe_markdown_table(bucket_counts),
        "",
        "## Focus Model Retention",
        "",
        safe_markdown_table(focus),
        "",
        "## Full Retention Summary",
        "",
        safe_markdown_table(retention),
        "",
        "## Interpretation",
        "",
        "- raw_asset: ordinary asset-level cross-sectional RankIC.",
        "- theme_neutral_asset: RankIC after subtracting each origin_date x theme_bucket mean from both prediction and realized return.",
        "- theme_selection: RankIC among theme buckets, using each bucket's mean prediction and realized return.",
        "- neutral_retention: theme_neutral_asset / raw_asset. Higher means more within-theme ranking signal remains.",
        "",
        f"Saved window RankIC: `{rows_path}`",
        f"Saved summary: `{summary_path}`",
        f"Saved retention: `{retention_path}`",
        f"Saved theme exposure: `{exposure_path}`",
        f"Saved buckets: `{buckets_path}`",
    ]
    report_path.write_text("\n".join(report_lines) + "\n", encoding="utf-8")

    print(focus.to_string(index=False))
    print(f"\nSaved report: {report_path}")
    print(f"Saved retention: {retention_path}")


if __name__ == "__main__":
    main()
