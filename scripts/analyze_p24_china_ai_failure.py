from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA = PROJECT_ROOT / "data" / "processed"
CONFIGS = PROJECT_ROOT / "configs"
METRICS = PROJECT_ROOT / "results" / "metrics"

FEATURES = DATA / "yfinance_finlite_china_ai_extended_features.csv"
P22_WINDOWS = METRICS / "p22_frozen_external_validation_window_rankic.csv"
P22_SUMMARY = METRICS / "p22_frozen_external_validation_summary.csv"
MANIFEST = CONFIGS / "stock_universes.csv"

FROZEN_START = pd.Timestamp("2025-10-01")

OUT_PERIOD = METRICS / "p24_china_ai_failure_period_summary.csv"
OUT_FEATURE_SHIFT = METRICS / "p24_china_ai_failure_feature_shift.csv"
OUT_SYMBOL_SHIFT = METRICS / "p24_china_ai_failure_symbol_shift.csv"
OUT_MONTHLY_RANKIC = METRICS / "p24_china_ai_failure_monthly_rankic.csv"
OUT_REPORT = METRICS / "p24_china_ai_failure_report.md"


def fmt(value: object, digits: int = 6) -> str:
    if value is None or pd.isna(value):
        return "nan"
    if isinstance(value, (float, np.floating)):
        return f"{float(value):.{digits}f}"
    return str(value)


def markdown_table(frame: pd.DataFrame, columns: list[str], max_rows: int | None = None) -> str:
    if frame.empty:
        return "(empty)"
    data = frame[columns].head(max_rows).copy() if max_rows else frame[columns].copy()
    lines = ["|" + "|".join(columns) + "|", "|" + "|".join(["---"] * len(columns)) + "|"]
    for _, row in data.iterrows():
        lines.append("|" + "|".join(fmt(row[col]) for col in columns) + "|")
    return "\n".join(lines)


def load_manifest() -> pd.DataFrame:
    if not MANIFEST.exists():
        return pd.DataFrame(columns=["symbol", "name", "theme", "baskets"])
    manifest = pd.read_csv(MANIFEST)
    return manifest[["symbol", "name", "theme", "baskets"]].drop_duplicates("symbol")


def load_features() -> pd.DataFrame:
    data = pd.read_csv(FEATURES, low_memory=False)
    data["date"] = pd.to_datetime(data["date"])
    data = data[data["split"] == "test"].copy()
    data["period"] = np.where(data["date"] >= FROZEN_START, "frozen", "dev_test")
    data = data.sort_values(["symbol", "date"]).copy()
    for horizon in [1, 5, 20, 30]:
        target_col = f"target_return_{horizon}"
        if target_col not in data.columns:
            data[target_col] = data.groupby("symbol", sort=False)["log_close"].shift(-horizon) - data["log_close"]
    return data


def build_period_summary(features: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for horizon in [5, 20, 30]:
        target_col = f"target_return_{horizon}"
        date_stats = (
            features.dropna(subset=[target_col])
            .groupby(["period", "date"], as_index=False)
            .agg(
                date_mean_return=(target_col, "mean"),
                date_median_return=(target_col, "median"),
                cross_sectional_dispersion=(target_col, "std"),
                positive_asset_rate=(target_col, lambda x: float((x > 0).mean())),
                asset_count=("symbol", "nunique"),
                realized_vol_20=("realized_vol_20", "mean"),
                theme_vol_20=("theme_market_realized_vol_20", "mean"),
                volume_z_20=("volume_z_20", "mean"),
            )
        )
        for period, group in date_stats.groupby("period", sort=True):
            rows.append(
                {
                    "period": period,
                    "horizon": horizon,
                    "date_count": int(group["date"].nunique()),
                    "origin_start": group["date"].min().date().isoformat(),
                    "origin_end": group["date"].max().date().isoformat(),
                    "mean_date_return": float(group["date_mean_return"].mean()),
                    "median_date_return": float(group["date_median_return"].mean()),
                    "mean_cross_sectional_dispersion": float(group["cross_sectional_dispersion"].mean()),
                    "mean_positive_asset_rate": float(group["positive_asset_rate"].mean()),
                    "mean_asset_count": float(group["asset_count"].mean()),
                    "mean_realized_vol_20": float(group["realized_vol_20"].mean()),
                    "mean_theme_vol_20": float(group["theme_vol_20"].mean()),
                    "mean_volume_z_20": float(group["volume_z_20"].mean()),
                }
            )
    out = pd.DataFrame(rows).sort_values(["horizon", "period"])
    return out


def build_feature_shift(features: pd.DataFrame) -> pd.DataFrame:
    candidates = [
        "log_return",
        "return_mean_5",
        "return_mean_20",
        "realized_vol_5",
        "realized_vol_20",
        "volume_z_20",
        "candle_body",
        "candle_range",
        "upper_shadow",
        "lower_shadow",
        "market_return",
        "market_return_mean_20",
        "market_realized_vol_20",
        "theme_market_return",
        "theme_market_return_mean_20",
        "theme_market_realized_vol_20",
        "theme_excess_return",
        "target_return_5",
        "target_return_20",
        "target_return_30",
    ]
    rows = []
    for col in [c for c in candidates if c in features.columns]:
        dev = pd.to_numeric(features.loc[features["period"] == "dev_test", col], errors="coerce").dropna()
        frozen = pd.to_numeric(features.loc[features["period"] == "frozen", col], errors="coerce").dropna()
        if dev.empty or frozen.empty:
            continue
        pooled_std = pd.concat([dev, frozen]).std(ddof=1)
        delta = float(frozen.mean() - dev.mean())
        rows.append(
            {
                "feature": col,
                "dev_test_mean": float(dev.mean()),
                "frozen_mean": float(frozen.mean()),
                "delta": delta,
                "pooled_std": float(pooled_std) if pd.notna(pooled_std) else np.nan,
                "standardized_delta": float(delta / pooled_std) if pd.notna(pooled_std) and pooled_std else np.nan,
                "dev_test_median": float(dev.median()),
                "frozen_median": float(frozen.median()),
            }
        )
    out = pd.DataFrame(rows)
    out["abs_standardized_delta"] = out["standardized_delta"].abs()
    return out.sort_values("abs_standardized_delta", ascending=False)


def build_symbol_shift(features: pd.DataFrame, manifest: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for symbol, group in features.groupby("symbol", sort=True):
        item: dict[str, object] = {"symbol": symbol}
        for period in ["dev_test", "frozen"]:
            sub = group[group["period"] == period]
            item[f"{period}_h20_mean_return"] = float(sub["target_return_20"].mean())
            item[f"{period}_h20_positive_rate"] = float((sub["target_return_20"] > 0).mean())
            item[f"{period}_realized_vol_20"] = float(sub["realized_vol_20"].mean())
            item[f"{period}_volume_z_20"] = float(sub["volume_z_20"].mean())
            item[f"{period}_row_count"] = int(sub["target_return_20"].notna().sum())
        item["h20_return_delta"] = item["frozen_h20_mean_return"] - item["dev_test_h20_mean_return"]
        item["vol20_delta"] = item["frozen_realized_vol_20"] - item["dev_test_realized_vol_20"]
        rows.append(item)
    out = pd.DataFrame(rows)
    out = out.merge(manifest, on="symbol", how="left")
    order = [
        "symbol",
        "name",
        "theme",
        "baskets",
        "dev_test_h20_mean_return",
        "frozen_h20_mean_return",
        "h20_return_delta",
        "dev_test_h20_positive_rate",
        "frozen_h20_positive_rate",
        "dev_test_realized_vol_20",
        "frozen_realized_vol_20",
        "vol20_delta",
        "dev_test_row_count",
        "frozen_row_count",
    ]
    return out[order].sort_values("h20_return_delta")


def build_monthly_rankic() -> pd.DataFrame:
    if not P22_WINDOWS.exists():
        return pd.DataFrame()
    windows = pd.read_csv(P22_WINDOWS)
    windows = windows[windows["market"] == "china_ai_extended"].copy()
    if windows.empty:
        return windows
    windows["origin_date"] = pd.to_datetime(windows["origin_date"])
    windows["period"] = np.where(windows["origin_date"] >= FROZEN_START, "frozen", "dev_test")
    windows["month"] = windows["origin_date"].dt.to_period("M").astype(str)
    monthly = (
        windows.groupby(["model_family", "model", "horizon", "period", "month"], as_index=False)
        .agg(
            window_count=("rank_ic", "size"),
            mean_rankic=("rank_ic", "mean"),
            positive_rate=("rank_ic", lambda x: float((x.dropna() > 0).mean()) if len(x.dropna()) else np.nan),
            long_short=("long_short_spread", "mean"),
            mean_asset_count=("asset_count", "mean"),
        )
        .sort_values(["horizon", "model", "month"])
    )
    return monthly


def p22_china_ai_summary() -> pd.DataFrame:
    if not P22_SUMMARY.exists():
        return pd.DataFrame()
    summary = pd.read_csv(P22_SUMMARY)
    return summary[summary["market"] == "china_ai_extended"].sort_values(["horizon", "model", "period"])


def write_report(
    period: pd.DataFrame,
    feature_shift: pd.DataFrame,
    symbol_shift: pd.DataFrame,
    monthly: pd.DataFrame,
    p22_summary: pd.DataFrame,
) -> None:
    h20_period = period[period["horizon"] == 20].copy()
    worst_symbols = symbol_shift.sort_values("h20_return_delta").head(8)
    best_symbols = symbol_shift.sort_values("h20_return_delta", ascending=False).head(8)
    frozen_months = monthly[monthly["period"] == "frozen"].copy()
    frozen_months = frozen_months.sort_values(["horizon", "mean_rankic"])
    lines = [
        "# P24 China AI Frozen Failure Analysis",
        "",
        "生成日期：2026-06-03",
        "",
        "## 核心结论",
        "",
        "P24 用同一个 P22 frozen cutoff 解释 China AI extended 为什么不能直接写成成功外推：dev/test 段可以出现正 RankIC，但 2025-10-01 后 frozen tail 同时出现收益环境、波动环境和排序关系变化，h20 Ridge K-line frozen RankIC = -0.110794。",
        "",
        "这不是要删掉 AI 股池，而是把它写成限制：我们的主胜点更稳地出现在 ETF/主题轮动，不是单一拥挤题材个股池。",
        "",
        "## h20 Period Summary",
        "",
        markdown_table(
            h20_period,
            [
                "period",
                "date_count",
                "origin_start",
                "origin_end",
                "mean_date_return",
                "mean_cross_sectional_dispersion",
                "mean_positive_asset_rate",
                "mean_realized_vol_20",
                "mean_theme_vol_20",
                "mean_volume_z_20",
            ],
        ),
        "",
        "## P22 China AI Model Summary",
        "",
        markdown_table(
            p22_summary,
            [
                "model_family",
                "model",
                "horizon",
                "period",
                "window_count",
                "mean_rankic",
                "positive_rate",
                "long_short",
                "directional_accuracy",
            ],
        ),
        "",
        "## Largest Feature Shifts",
        "",
        markdown_table(
            feature_shift,
            [
                "feature",
                "dev_test_mean",
                "frozen_mean",
                "delta",
                "standardized_delta",
                "dev_test_median",
                "frozen_median",
            ],
            max_rows=12,
        ),
        "",
        "## Worst Symbol-level h20 Shifts",
        "",
        markdown_table(
            worst_symbols,
            [
                "symbol",
                "name",
                "theme",
                "dev_test_h20_mean_return",
                "frozen_h20_mean_return",
                "h20_return_delta",
                "dev_test_h20_positive_rate",
                "frozen_h20_positive_rate",
            ],
        ),
        "",
        "## Best Symbol-level h20 Shifts",
        "",
        markdown_table(
            best_symbols,
            [
                "symbol",
                "name",
                "theme",
                "dev_test_h20_mean_return",
                "frozen_h20_mean_return",
                "h20_return_delta",
                "dev_test_h20_positive_rate",
                "frozen_h20_positive_rate",
            ],
        ),
        "",
        "## Worst Frozen Monthly RankIC Rows",
        "",
        markdown_table(
            frozen_months,
            ["model_family", "model", "horizon", "month", "window_count", "mean_rankic", "positive_rate", "long_short"],
            max_rows=12,
        ),
        "",
        "## 报告写法",
        "",
        "可以把 P24 写成失败分析而非失败遮盖：China AI extended 是更难的单一题材个股池，frozen 后排序关系和收益结构发生漂移，说明模型需要 theme/regime-aware validation，不能用 ETF 结论直接替代个股结论。",
        "",
        f"Period CSV：`{OUT_PERIOD.relative_to(PROJECT_ROOT)}`",
        f"Feature shift CSV：`{OUT_FEATURE_SHIFT.relative_to(PROJECT_ROOT)}`",
        f"Symbol shift CSV：`{OUT_SYMBOL_SHIFT.relative_to(PROJECT_ROOT)}`",
        f"Monthly RankIC CSV：`{OUT_MONTHLY_RANKIC.relative_to(PROJECT_ROOT)}`",
    ]
    OUT_REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    features = load_features()
    manifest = load_manifest()
    period = build_period_summary(features)
    feature_shift = build_feature_shift(features)
    symbol_shift = build_symbol_shift(features, manifest)
    monthly = build_monthly_rankic()
    summary = p22_china_ai_summary()

    period.to_csv(OUT_PERIOD, index=False)
    feature_shift.to_csv(OUT_FEATURE_SHIFT, index=False)
    symbol_shift.to_csv(OUT_SYMBOL_SHIFT, index=False)
    monthly.to_csv(OUT_MONTHLY_RANKIC, index=False)
    write_report(period, feature_shift, symbol_shift, monthly, summary)

    print(f"Saved period summary: {OUT_PERIOD}")
    print(f"Saved feature shift: {OUT_FEATURE_SHIFT}")
    print(f"Saved symbol shift: {OUT_SYMBOL_SHIFT}")
    print(f"Saved monthly RankIC: {OUT_MONTHLY_RANKIC}")
    print(f"Saved report: {OUT_REPORT}")
    print(period[period["horizon"] == 20].to_string(index=False))
    print(summary[summary["period"] == "frozen"][["model", "horizon", "mean_rankic", "positive_rate", "long_short"]].to_string(index=False))


if __name__ == "__main__":
    main()
