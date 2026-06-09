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
from tsfm_finance.data.universe import select_symbols_from_manifest


METRICS = PROJECT_ROOT / "results" / "metrics"
SCORES = PROJECT_ROOT / "results" / "scores"
P26B_DIRECTIONS = METRICS / "p26b_cost_aware_deployment_directions.csv"
DEFAULT_DATA = PROJECT_ROOT / "data" / "processed" / "yfinance_personal_watchlist_daily_ohlcv_latest.csv"
DEFAULT_MANIFEST = PROJECT_ROOT / "configs" / "stock_universes.csv"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Score the latest personal watchlist with a P26b deployment student. "
            "This is a research ranking, not investment advice."
        )
    )
    parser.add_argument("--data", default=str(DEFAULT_DATA))
    parser.add_argument("--manifest", default=str(DEFAULT_MANIFEST))
    parser.add_argument("--directions", default=str(P26B_DIRECTIONS))
    parser.add_argument("--universe", nargs="+", default=["personal_watchlist"])
    parser.add_argument("--as-of-date", default=None)
    parser.add_argument("--allow-stale-days", type=int, default=0)
    parser.add_argument("--top-k", type=int, default=12)
    parser.add_argument("--output", default=str(SCORES / "p26b_latest_personal_watchlist_scores.csv"))
    parser.add_argument("--report", default=str(METRICS / "p27_latest_p26b_personal_watchlist_report.md"))
    return parser.parse_args()


def coarse_theme_bucket(theme: str, baskets: str = "") -> str:
    theme = str(theme or "").lower()
    baskets = str(baskets or "").lower()
    if any(item in theme for item in ["medical", "healthcare"]):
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
            "display_panel",
            "electronics_distribution",
            "telecom_cloud",
            "game",
        ]
    ) or "personal_ai" in baskets:
        return "ai_tech"
    if any(item in theme for item in ["nasdaq", "hk_internet", "hk_tech", "innovation_growth"]):
        return "global_growth"
    if any(item in theme for item in ["csi300", "csi_a500", "shanghai_composite", "szse50", "small_cap"]):
        return "broad_beta"
    if any(item in theme for item in ["gold", "treasury_bond"]):
        return "defensive_assets"
    if "securities" in theme or "banking" in theme or "insurance" in theme:
        return "financials"
    if any(item in theme for item in ["green_energy", "ev_battery", "new_energy"]):
        return "green_energy_ev"
    if any(item in theme for item in ["aerospace", "military"]):
        return "defense_aerospace"
    if any(item in theme for item in ["nonferrous", "rare_earth", "oil_gas", "chemical"]):
        return "cyclical_resources"
    if any(item in theme for item in ["real_estate", "airline", "consumer", "textile", "retail"]):
        return "domestic_cycle"
    return "other_theme"


def read_manifest(path: Path) -> pd.DataFrame:
    manifest = pd.read_csv(path)
    manifest["theme_bucket"] = [
        coarse_theme_bucket(theme, baskets)
        for theme, baskets in zip(manifest["theme"].fillna(""), manifest["baskets"].fillna(""))
    ]
    manifest["asset_type"] = np.where(manifest["region"].astype(str).str.contains("etf", case=False), "etf", "stock")
    return manifest


def latest_rows(features: pd.DataFrame, as_of: pd.Timestamp, allow_stale_days: int, feature_cols: list[str]) -> pd.DataFrame:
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
        raise ValueError("No latest rows available for scoring.")
    return pd.DataFrame(rows).reset_index(drop=True)


def design_matrix(train: pd.DataFrame, score: pd.DataFrame, feature_cols: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    cat_cols = ["theme_bucket", "asset_type"]
    combined = pd.concat(
        [
            train[feature_cols + cat_cols].assign(__part="train"),
            score[feature_cols + cat_cols].assign(__part="score"),
        ],
        ignore_index=True,
    )
    encoded = pd.get_dummies(combined, columns=cat_cols, dummy_na=False)
    encoded = encoded.drop(columns=["__part"])
    train_x = encoded.iloc[: len(train)].copy()
    score_x = encoded.iloc[len(train) :].copy()
    return train_x, score_x


def rank_percentiles(frame: pd.DataFrame, score_col: str, horizon: int) -> pd.DataFrame:
    out = frame.copy()
    out[f"rank_h{horizon}"] = out[score_col].rank(ascending=False, method="min").astype(int)
    denom = max(len(out) - 1, 1)
    out[f"percentile_h{horizon}"] = 1.0 - (out[f"rank_h{horizon}"] - 1.0) / denom
    return out


def mimic_rankic(train: pd.DataFrame, feature_cols: list[str]) -> float:
    dev = train[train["period"].isin(["development", "pseudo_frozen_validation"])].copy()
    frozen = train[train["period"] == "frozen"].copy()
    if dev.empty or frozen.empty:
        return float("nan")
    x_dev, x_frozen = design_matrix(dev, frozen, feature_cols)
    model = make_pipeline(StandardScaler(), Ridge(alpha=10.0))
    model.fit(x_dev, dev["teacher_score"].astype(float))
    frozen = frozen.copy()
    frozen["student_score"] = model.predict(x_frozen)
    vals = []
    for _, group in frozen.groupby("date"):
        if group["teacher_score"].nunique() < 2 or group["student_score"].nunique() < 2:
            continue
        vals.append(group["teacher_score"].rank().corr(group["student_score"].rank()))
    return float(np.nanmean(vals)) if vals else float("nan")


def fit_horizon_student(
    features: pd.DataFrame,
    directions: pd.DataFrame,
    latest: pd.DataFrame,
    manifest: pd.DataFrame,
    feature_cols: list[str],
    horizon: int,
) -> tuple[pd.DataFrame, dict[str, object]]:
    teacher = directions[directions["horizon"] == horizon].copy()
    teacher["origin_date"] = pd.to_datetime(teacher["origin_date"])
    teacher = teacher.rename(columns={"origin_date": "date", "score": "teacher_score"})
    train = features.merge(
        teacher[["symbol", "date", "period", "teacher_score", "candidate"]],
        on=["symbol", "date"],
        how="inner",
    )
    train = train.merge(
        manifest[["symbol", "name", "region", "theme", "baskets", "theme_bucket", "asset_type"]],
        on="symbol",
        how="left",
    )
    latest_h = latest.merge(
        manifest[["symbol", "name", "region", "theme", "baskets", "theme_bucket", "asset_type"]],
        on="symbol",
        how="left",
    )
    train = train.dropna(subset=feature_cols + ["teacher_score"]).copy()
    latest_h = latest_h.dropna(subset=feature_cols).copy()
    if train.empty or latest_h.empty:
        raise ValueError(f"No train/latest rows for h{horizon}.")

    mimic = mimic_rankic(train, feature_cols)
    x_train, x_latest = design_matrix(train, latest_h, feature_cols)
    model = make_pipeline(StandardScaler(), Ridge(alpha=10.0))
    model.fit(x_train, train["teacher_score"].astype(float))
    scored = latest_h[["symbol", "date", "close", "volume", "name", "region", "theme", "baskets", "theme_bucket", "asset_type"]].copy()
    scored[f"student_score_h{horizon}"] = model.predict(x_latest)
    scored = rank_percentiles(scored, f"student_score_h{horizon}", horizon)
    diagnostics = {
        "horizon": horizon,
        "teacher_rows": int(len(train)),
        "teacher_symbols": int(train["symbol"].nunique()),
        "latest_symbols": int(len(scored)),
        "student_frozen_mimic_rankic": mimic,
        "teacher_candidate": ",".join(sorted(train["candidate"].dropna().astype(str).unique())[:4]),
    }
    return scored, diagnostics


def merge_horizons(frames: list[pd.DataFrame]) -> pd.DataFrame:
    base_cols = ["symbol", "date", "close", "volume", "name", "region", "theme", "baskets", "theme_bucket", "asset_type"]
    merged: pd.DataFrame | None = None
    for frame in frames:
        horizon = int([col for col in frame.columns if col.startswith("student_score_h")][0].replace("student_score_h", ""))
        keep = base_cols + [f"student_score_h{horizon}", f"rank_h{horizon}", f"percentile_h{horizon}"]
        part = frame[keep].copy()
        if merged is None:
            merged = part
        else:
            merged = merged.merge(part, on=base_cols, how="outer")
    if merged is None:
        raise ValueError("No horizon score frames.")
    for col in ["percentile_h5", "percentile_h20", "percentile_h30"]:
        if col not in merged.columns:
            merged[col] = np.nan
    merged["p26b_latest_score"] = (
        0.15 * merged["percentile_h5"].fillna(0.5)
        + 0.70 * merged["percentile_h20"].fillna(0.5)
        + 0.15 * merged["percentile_h30"].fillna(0.5)
    )
    merged["p26b_latest_rank"] = merged["p26b_latest_score"].rank(ascending=False, method="min").astype(int)
    denom = max(len(merged) - 1, 1)
    merged["p26b_latest_percentile"] = 1.0 - (merged["p26b_latest_rank"] - 1.0) / denom
    merged = merged.sort_values(["p26b_latest_rank", "symbol"]).reset_index(drop=True)
    return merged


def markdown_table(frame: pd.DataFrame, columns: list[str], max_rows: int) -> str:
    data = frame[columns].head(max_rows).copy()
    if data.empty:
        return "(empty)"
    lines = ["|" + "|".join(columns) + "|", "|" + "|".join(["---"] * len(columns)) + "|"]
    for _, row in data.iterrows():
        cells = []
        for col in columns:
            value = row[col]
            if isinstance(value, (float, np.floating)):
                cells.append(f"{float(value):.6g}")
            else:
                cells.append(str(value))
        lines.append("|" + "|".join(cells) + "|")
    return "\n".join(lines)


def write_report(output: Path, scored: pd.DataFrame, diagnostics: pd.DataFrame, report: Path, top_k: int) -> None:
    cols = [
        "p26b_latest_rank",
        "symbol",
        "name",
        "asset_type",
        "theme",
        "close",
        "p26b_latest_score",
        "rank_h5",
        "rank_h20",
        "rank_h30",
    ]
    top = scored.sort_values("p26b_latest_rank")
    stock_top = top[top["asset_type"] == "stock"]
    etf_top = top[top["asset_type"] == "etf"]
    lines = [
        "# P27 Latest P26b Personal Watchlist Scores",
        "",
        f"as_of_date: `{str(pd.Timestamp(scored['date'].max()).date())}`",
        "",
        "This is a research cross-sectional ranking, not investment advice. The P26b teacher was strongest on ETF/theme-rotation tasks; stock-only rows are extrapolations and should be read with lower confidence.",
        "",
        "## Diagnostics",
        "",
        markdown_table(diagnostics, ["horizon", "teacher_rows", "teacher_symbols", "latest_symbols", "student_frozen_mimic_rankic", "teacher_candidate"], max_rows=10),
        "",
        "## Top Overall",
        "",
        markdown_table(top, cols, top_k),
        "",
        "## Top Stock-only",
        "",
        markdown_table(stock_top, cols, top_k),
        "",
        "## Top ETF-only",
        "",
        markdown_table(etf_top, cols, top_k),
        "",
        f"Saved scores: `{output.relative_to(PROJECT_ROOT)}`",
    ]
    report.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    data_path = Path(args.data)
    manifest_path = Path(args.manifest)
    directions_path = Path(args.directions)
    output = Path(args.output)
    report = Path(args.report)

    symbols = select_symbols_from_manifest(path=manifest_path, baskets=args.universe)
    ohlcv = pd.read_csv(data_path)
    ohlcv["date"] = pd.to_datetime(ohlcv["date"])
    for col in ["open", "high", "low", "close", "volume"]:
        ohlcv[col] = pd.to_numeric(ohlcv[col], errors="coerce")
    ohlcv = ohlcv[ohlcv["symbol"].isin(symbols)].dropna(subset=["open", "high", "low", "close"]).copy()
    if ohlcv.empty:
        raise SystemExit("No OHLCV data after filtering personal_watchlist.")

    as_of = pd.Timestamp(args.as_of_date) if args.as_of_date else pd.Timestamp(ohlcv["date"].max())
    manifest = read_manifest(manifest_path)
    directions = pd.read_csv(directions_path)
    directions["origin_date"] = pd.to_datetime(directions["origin_date"])

    features = build_financial_features(
        ohlcv[ohlcv["date"] <= as_of].copy(),
        horizons=[1, 5, 10, 20, 30],
        market_symbols=symbols,
        train_end="2021-12-31",
        val_end="2023-12-31",
    )
    feature_cols = [col for col in finlite_feature_columns() if col in features.columns]
    latest = latest_rows(features, as_of=as_of, allow_stale_days=args.allow_stale_days, feature_cols=feature_cols)

    horizon_frames: list[pd.DataFrame] = []
    diagnostics: list[dict[str, object]] = []
    for horizon in [5, 20, 30]:
        frame, diag = fit_horizon_student(features, directions, latest, manifest, feature_cols, horizon)
        horizon_frames.append(frame)
        diagnostics.append(diag)
    scored = merge_horizons(horizon_frames)
    scored["date"] = pd.to_datetime(scored["date"]).dt.date.astype(str)
    front = [
        "p26b_latest_rank",
        "symbol",
        "name",
        "asset_type",
        "theme",
        "theme_bucket",
        "date",
        "close",
        "p26b_latest_score",
        "p26b_latest_percentile",
        "rank_h5",
        "rank_h20",
        "rank_h30",
        "percentile_h5",
        "percentile_h20",
        "percentile_h30",
        "student_score_h5",
        "student_score_h20",
        "student_score_h30",
    ]
    scored = scored[front + [col for col in scored.columns if col not in front]]
    output.parent.mkdir(parents=True, exist_ok=True)
    report.parent.mkdir(parents=True, exist_ok=True)
    scored.to_csv(output, index=False, float_format="%.12g")
    diagnostics_df = pd.DataFrame(diagnostics)
    write_report(output, scored, diagnostics_df, report, args.top_k)

    show_cols = [
        "p26b_latest_rank",
        "symbol",
        "name",
        "asset_type",
        "theme",
        "close",
        "p26b_latest_score",
        "rank_h5",
        "rank_h20",
        "rank_h30",
    ]
    print(f"As-of date: {as_of.date().isoformat()}")
    print(f"Scored assets: {len(scored)}")
    print(f"Saved scores: {output}")
    print(f"Saved report: {report}")
    print("\nDiagnostics:")
    print(diagnostics_df.to_string(index=False))
    print("\nTop overall:")
    print(scored.head(args.top_k)[show_cols].to_string(index=False))
    print("\nTop stock-only:")
    print(scored[scored["asset_type"] == "stock"].head(args.top_k)[show_cols].to_string(index=False))
    print("\nTop ETF-only:")
    print(scored[scored["asset_type"] == "etf"].head(args.top_k)[show_cols].to_string(index=False))
    print("\nInterpretation: research ranking only, not investment advice.")


if __name__ == "__main__":
    main()
