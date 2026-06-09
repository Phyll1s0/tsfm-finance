from __future__ import annotations

import os
import re
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(PROJECT_ROOT / ".cache" / "matplotlib"))

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

METRICS = PROJECT_ROOT / "results" / "metrics"
DATA = PROJECT_ROOT / "data" / "processed"
OUT_SUMMARY = METRICS / "p22_frozen_external_validation_summary.csv"
OUT_WINDOWS = METRICS / "p22_frozen_external_validation_window_rankic.csv"
OUT_CONFIGS = METRICS / "p22_frozen_external_validation_configs.csv"
OUT_REPORT = METRICS / "p22_frozen_external_validation_report.md"

FROZEN_START = pd.Timestamp("2025-10-01")
CHINA_AI_SEEDS = [11, 13, 17, 19, 23]
RIDGE_ALPHAS = [0.01, 0.1, 1.0, 10.0, 100.0, 1000.0]


def fmt(value: object, digits: int = 6) -> str:
    if value is None or pd.isna(value):
        return "nan"
    return f"{float(value):.{digits}f}"


def markdown_table(data: pd.DataFrame, columns: list[str]) -> str:
    if data.empty:
        return "(empty)"
    lines = ["|" + "|".join(columns) + "|", "|" + "|".join(["---"] * len(columns)) + "|"]
    for _, row in data[columns].iterrows():
        cells = []
        for column in columns:
            value = row[column]
            cells.append(fmt(value) if isinstance(value, (float, np.floating)) else str(value))
        lines.append("|" + "|".join(cells) + "|")
    return "\n".join(lines)


def rank_ic(frame: pd.DataFrame, true_col: str = "true_return", score_col: str = "score") -> float:
    clean = frame.dropna(subset=[true_col, score_col])
    if clean[true_col].nunique(dropna=True) < 2 or clean[score_col].nunique(dropna=True) < 2:
        return float("nan")
    return float(clean[true_col].rank(method="average").corr(clean[score_col].rank(method="average")))


def direction_acc(frame: pd.DataFrame, true_col: str = "true_return", score_col: str = "score") -> float:
    clean = frame.dropna(subset=[true_col, score_col])
    clean = clean[(clean[true_col] != 0) & (clean[score_col] != 0)]
    if clean.empty:
        return float("nan")
    return float((np.sign(clean[true_col]) == np.sign(clean[score_col])).mean())


def window_rankic(
    predictions: pd.DataFrame,
    market: str,
    model_family: str,
    model: str,
    horizon: int,
    protocol: str,
    source: str,
    min_assets: int = 8,
    fraction: float = 0.2,
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    data = predictions.copy()
    data["origin_date"] = pd.to_datetime(data["origin_date"])
    for origin_date, group in data.groupby("origin_date", sort=True):
        clean = group.dropna(subset=["true_return", "score"]).drop_duplicates("symbol", keep="last")
        if len(clean) < min_assets:
            continue
        score_unique = clean["score"].nunique(dropna=True)
        if score_unique < 2:
            continue
        ordered = clean.sort_values("score", ascending=False)
        side_count = max(1, int(np.floor(len(ordered) * fraction)))
        top = ordered.head(side_count)
        bottom = ordered.tail(side_count)
        rows.append(
            {
                "market": market,
                "model_family": model_family,
                "model": model,
                "horizon": int(horizon),
                "protocol": protocol,
                "source": source,
                "origin_date": origin_date.date().isoformat(),
                "asset_count": int(len(clean)),
                "rank_ic": rank_ic(clean),
                "directional_accuracy": direction_acc(clean),
                "long_short_spread": float(top["true_return"].mean() - bottom["true_return"].mean()),
                "top_mean_true_return": float(top["true_return"].mean()),
                "bottom_mean_true_return": float(bottom["true_return"].mean()),
            }
        )
    return pd.DataFrame(rows)


def summarize_windows(windows: pd.DataFrame) -> pd.DataFrame:
    if windows.empty:
        return pd.DataFrame()
    data = windows.copy()
    data["origin_date"] = pd.to_datetime(data["origin_date"])
    data["period"] = np.where(data["origin_date"] >= FROZEN_START, "frozen", "dev_test")

    def ir(values: pd.Series) -> float:
        clean = values.dropna()
        std = clean.std(ddof=1)
        if clean.empty or pd.isna(std) or std == 0:
            return float("nan")
        return float(clean.mean() / std)

    out = (
        data.groupby(["market", "model_family", "model", "horizon", "protocol", "source", "period"], as_index=False)
        .agg(
            window_count=("rank_ic", "size"),
            valid_rank_ic_count=("rank_ic", "count"),
            mean_rankic=("rank_ic", "mean"),
            median_rankic=("rank_ic", "median"),
            positive_rate=("rank_ic", lambda x: float((x.dropna() > 0).mean()) if len(x.dropna()) else np.nan),
            rankic_ir=("rank_ic", ir),
            long_short=("long_short_spread", "mean"),
            directional_accuracy=("directional_accuracy", "mean"),
            mean_asset_count=("asset_count", "mean"),
            origin_start=("origin_date", "min"),
            origin_end=("origin_date", "max"),
        )
        .sort_values(["market", "horizon", "period", "mean_rankic"], ascending=[True, True, True, False])
    )
    out["origin_start"] = out["origin_start"].dt.date.astype(str)
    out["origin_end"] = out["origin_end"].dt.date.astype(str)
    return out


def p21c_personal_windows() -> pd.DataFrame:
    data = pd.read_csv(METRICS / "p21c_rank_ensemble_window_rankic.csv")
    data = data[data["model"].str.startswith("p21c_locked_p19c_seed_rank_ensemble")].copy()
    data["market"] = "personal_watchlist_etf"
    data["model_family"] = "P21c locked seed-rank ensemble"
    data["protocol"] = "fixed Card C test split"
    data["source"] = "results/metrics/p21c_rank_ensemble_window_rankic.csv"
    return data[
        [
            "market",
            "model_family",
            "model",
            "horizon",
            "protocol",
            "source",
            "origin_date",
            "asset_count",
            "rank_ic",
            "long_short_spread",
            "top_mean_true_return",
            "bottom_mean_true_return",
        ]
    ].assign(directional_accuracy=np.nan)


def p14_external_summary_rows() -> pd.DataFrame:
    path = METRICS / "p14_frozen_holdout_final_focus.csv"
    if not path.exists():
        return pd.DataFrame()
    data = pd.read_csv(path)
    rows = []
    for row in data.to_dict("records"):
        rows.append(
            {
                "market": row["market"],
                "model_family": "P14 locked P9 frozen holdout",
                "model": row["final_model"],
                "horizon": int(row["horizon"]),
                "protocol": "P9 dev-selected frozen holdout",
                "source": str(path.relative_to(PROJECT_ROOT)),
                "period": "frozen",
                "window_count": int(row["window_count"]),
                "valid_rank_ic_count": int(row["window_count"]),
                "mean_rankic": float(row["raw_asset"]),
                "median_rankic": np.nan,
                "positive_rate": float(row["positive_rank_ic_rate"]),
                "rankic_ir": float(row["rank_ic_ir"]),
                "long_short": float(row["mean_long_short_spread"]),
                "directional_accuracy": np.nan,
                "mean_asset_count": np.nan,
                "origin_start": "",
                "origin_end": "",
                "theme_neutral_rankic": float(row.get("theme_neutral_asset", np.nan)),
                "theme_selection_rankic": float(row.get("theme_selection", np.nan)),
                "note": "P14 already locks model on development windows and evaluates frozen once.",
            }
        )
    return pd.DataFrame(rows)


def centered_rank(values: pd.Series) -> pd.Series:
    return values.rank(method="average", pct=True) - 0.5


def china_ai_h5_seed_ensemble_windows() -> pd.DataFrame:
    base: pd.DataFrame | None = None
    score_cols: list[str] = []
    for seed in CHINA_AI_SEEDS:
        path = METRICS / f"finlite_tsmixer_china_ai_extended_stage2_h5_ctx20_seed{seed}_directions.csv"
        if not path.exists():
            continue
        model = f"finlite_tsmixer_china_ai_extended_stage2_h5_ctx20_seed{seed}"
        data = pd.read_csv(path, low_memory=False)
        data = data[(data["split"] == "test") & (data["model"] == model)].copy()
        data["origin_date"] = pd.to_datetime(data["origin_date"])
        data[f"score_seed{seed}"] = data.groupby("origin_date")["pred_return"].transform(centered_rank)
        keep = data[["symbol", "origin_date", "true_return", f"score_seed{seed}"]]
        score_cols.append(f"score_seed{seed}")
        base = keep if base is None else base.merge(keep, on=["symbol", "origin_date", "true_return"], how="inner")
    if base is None or base.empty:
        return pd.DataFrame()
    base["score"] = base[score_cols].mean(axis=1)
    base = base.rename(columns={"origin_date": "origin_date"})
    return window_rankic(
        base,
        market="china_ai_extended",
        model_family="external TSMixer seed-rank ensemble",
        model="china_ai_extended_h5_ctx20_5seed_rank_ensemble",
        horizon=5,
        protocol="fixed train/val/test + frozen tail",
        source="results/metrics/finlite_tsmixer_china_ai_extended_stage2_h5_ctx20_seed*_directions.csv",
        min_assets=8,
    )


def make_china_ai_target(features: pd.DataFrame, horizon: int) -> pd.DataFrame:
    out = features.sort_values(["symbol", "date"]).copy()
    target_col = f"target_return_{horizon}"
    if target_col not in out.columns:
        out[target_col] = out.groupby("symbol", sort=False)["log_close"].shift(-horizon) - out["log_close"]
    out["target_raw"] = out[target_col]
    out["target_train"] = out[target_col] - out.groupby("date")[target_col].transform("mean")
    return out


def china_ai_feature_cols(features: pd.DataFrame) -> list[str]:
    blocked_prefix = ("target_",)
    blocked = {
        "symbol",
        "date",
        "split",
        "market_region",
        "theme_group",
        "name",
        "theme",
        "baskets",
        "target_raw",
        "target_train",
    }
    cols = []
    for col in features.columns:
        if col in blocked or any(col.startswith(prefix) for prefix in blocked_prefix):
            continue
        if pd.api.types.is_numeric_dtype(features[col]):
            cols.append(col)
    return cols


def val_rankic_for_alpha(train: pd.DataFrame, val: pd.DataFrame, feature_cols: list[str], alpha: float) -> float:
    model = make_pipeline(StandardScaler(), Ridge(alpha=alpha))
    model.fit(train[feature_cols], train["target_train"])
    pred = model.predict(val[feature_cols])
    temp = val[["symbol", "date", "target_raw"]].copy()
    temp = temp.rename(columns={"date": "origin_date", "target_raw": "true_return"})
    temp["score"] = pred
    rows = window_rankic(
        temp,
        market="china_ai_extended",
        model_family="validation",
        model=f"alpha_{alpha:g}",
        horizon=0,
        protocol="validation",
        source="internal",
        min_assets=8,
    )
    return float(rows["rank_ic"].mean()) if not rows.empty else float("nan")


def china_ai_ridge_windows() -> tuple[pd.DataFrame, pd.DataFrame]:
    path = DATA / "yfinance_finlite_china_ai_extended_features.csv"
    features = pd.read_csv(path)
    features["date"] = pd.to_datetime(features["date"])
    configs = []
    all_windows = []
    for horizon in [5, 20, 30]:
        frame = make_china_ai_target(features, horizon)
        feature_cols = china_ai_feature_cols(frame)
        frame = frame.dropna(subset=feature_cols + ["target_raw", "target_train", "split"]).copy()
        train = frame[frame["split"] == "train"].copy()
        val = frame[frame["split"] == "val"].copy()
        train_val = frame[frame["split"].isin(["train", "val"])].copy()
        test = frame[frame["split"] == "test"].copy()
        best_alpha = RIDGE_ALPHAS[0]
        best_score = float("-inf")
        for alpha in RIDGE_ALPHAS:
            score = val_rankic_for_alpha(train, val, feature_cols, alpha)
            if pd.notna(score) and score > best_score:
                best_alpha = alpha
                best_score = score
        model = make_pipeline(StandardScaler(), Ridge(alpha=best_alpha))
        model.fit(train_val[feature_cols], train_val["target_train"])
        pred = model.predict(test[feature_cols])
        out = test[["symbol", "date", "target_raw"]].copy()
        out = out.rename(columns={"date": "origin_date", "target_raw": "true_return"})
        out["score"] = pred
        all_windows.append(
            window_rankic(
                out,
                market="china_ai_extended",
                model_family="external Ridge K-line sanity",
                model=f"china_ai_extended_h{horizon}_ridge_kline",
                horizon=horizon,
                protocol="fixed train/val/test + frozen tail",
                source=str(path.relative_to(PROJECT_ROOT)),
                min_assets=8,
            )
        )
        configs.append(
            {
                "market": "china_ai_extended",
                "model": f"china_ai_extended_h{horizon}_ridge_kline",
                "horizon": horizon,
                "best_alpha": best_alpha,
                "val_mean_rankic": best_score,
                "feature_count": len(feature_cols),
                "train_rows": len(train),
                "val_rows": len(val),
                "test_rows": len(test),
            }
        )
    return pd.concat(all_windows, ignore_index=True), pd.DataFrame(configs)


def main() -> None:
    windows = [p21c_personal_windows()]
    ai_h5 = china_ai_h5_seed_ensemble_windows()
    if not ai_h5.empty:
        windows.append(ai_h5)
    ai_ridge, configs = china_ai_ridge_windows()
    windows.append(ai_ridge)
    window_df = pd.concat(windows, ignore_index=True)
    summary = summarize_windows(window_df)
    p14_rows = p14_external_summary_rows()
    if not p14_rows.empty:
        for col in ["theme_neutral_rankic", "theme_selection_rankic", "note"]:
            if col not in summary.columns:
                summary[col] = np.nan if col != "note" else ""
        summary = pd.concat([summary, p14_rows], ignore_index=True)

    summary["frozen_start"] = FROZEN_START.date().isoformat()
    window_df.to_csv(OUT_WINDOWS, index=False)
    summary.to_csv(OUT_SUMMARY, index=False)
    configs.to_csv(OUT_CONFIGS, index=False)

    frozen = summary[summary["period"] == "frozen"].copy()
    p21c_frozen = frozen[frozen["model_family"] == "P21c locked seed-rank ensemble"].sort_values("horizon")
    external_frozen = frozen[frozen["market"] != "personal_watchlist_etf"].sort_values(
        ["market", "horizon", "mean_rankic"],
        ascending=[True, True, False],
    )
    lines = [
        "# P22 Frozen External Validation Expansion",
        "",
        "生成日期：2026-06-03",
        "",
        "## 结论",
        "",
        "P22 把当前最强 Card C 模型 P21c 拆成 frozen tail，并把已有 P14 外部 holdout 与中国 AI extended sanity check 放到同一张表里。",
        "",
        "关键边界：P21c 是 personal ETF 神经模型的 locked seed-rank ensemble；P14 是 P9 层级/主题模型的外部 frozen；China AI Ridge/TSMixer 是外部池 sanity check。它们支持“金融 K-line 排序信号不是单一窗口幻觉”，但还不能写成完整跨市场 SOTA。",
        "",
        "## P21c Personal ETF Frozen Tail",
        "",
        markdown_table(
            p21c_frozen,
            [
                "market",
                "model",
                "horizon",
                "period",
                "window_count",
                "mean_rankic",
                "median_rankic",
                "positive_rate",
                "long_short",
                "origin_start",
                "origin_end",
            ],
        ),
        "",
        "## External Frozen / Sanity Checks",
        "",
        markdown_table(
            external_frozen,
            [
                "market",
                "model_family",
                "model",
                "horizon",
                "period",
                "window_count",
                "mean_rankic",
                "positive_rate",
                "long_short",
                "protocol",
            ],
        ),
        "",
        "## China AI Ridge Configs",
        "",
        markdown_table(configs, ["model", "horizon", "best_alpha", "val_mean_rankic", "feature_count", "test_rows"]),
        "",
        "## 写报告时的标准说法",
        "",
        "P22 支持把最终贡献写成：在有限算力下，我们不是只在一个测试窗口调参，而是用 frozen tail、外部 ETF、US ETF 与中国 AI 主题池做多层审计。P21c 在 personal ETF frozen tail 仍要逐 horizon 汇报；外部池若有负结果，也应作为限制写入。",
        "",
        f"Summary CSV：`{OUT_SUMMARY.relative_to(PROJECT_ROOT)}`",
        f"Window CSV：`{OUT_WINDOWS.relative_to(PROJECT_ROOT)}`",
        f"Configs CSV：`{OUT_CONFIGS.relative_to(PROJECT_ROOT)}`",
    ]
    OUT_REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Saved summary: {OUT_SUMMARY}")
    print(f"Saved windows: {OUT_WINDOWS}")
    print(f"Saved configs: {OUT_CONFIGS}")
    print(f"Saved report: {OUT_REPORT}")
    print(frozen.sort_values(['market', 'horizon', 'model_family']).to_string(index=False))


if __name__ == "__main__":
    main()
