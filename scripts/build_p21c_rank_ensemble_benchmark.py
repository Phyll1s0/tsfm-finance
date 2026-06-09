from __future__ import annotations

import os
import re
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(PROJECT_ROOT / ".cache" / "matplotlib"))

import numpy as np
import pandas as pd

METRICS = PROJECT_ROOT / "results" / "metrics"
OUT_SUMMARY = METRICS / "p21c_rank_ensemble_benchmark_summary.csv"
OUT_SELECTION = METRICS / "p21c_rank_ensemble_selection.csv"
OUT_CANDIDATES = METRICS / "p21c_rank_ensemble_candidates.csv"
OUT_WINDOW = METRICS / "p21c_rank_ensemble_window_rankic.csv"
OUT_REPORT = METRICS / "p21c_rank_ensemble_benchmark_report.md"

SEEDS = [7, 42, 2026]
HORIZONS = [5, 20, 30]

P19C_LOCKED = {
    5: {
        "family": "P15 plain TSMixer",
        "config": "p15_gpu_tsmixer_personal_watchlist_etf_full_h5_ctx20_dm128_b4",
        "loader": "p15",
        "score_col": "pred_return",
        "note": "P19c locked h5 short-horizon expert",
    },
    20: {
        "family": "P19 TimesFM path",
        "config": "p19_timesfm_path_tsmixer_personal_watchlist_etf_full_ctx20_dm128_b4_h30_rank_ic_smooth0p005",
        "loader": "p19",
        "score_col": "pred_return",
        "note": "P19c locked h20 path expert",
    },
    30: {
        "family": "P19 TimesFM path",
        "config": "p19_timesfm_path_tsmixer_personal_watchlist_etf_full_ctx20_dm128_b4_macro_rank_ic_smooth0p0",
        "loader": "p19",
        "score_col": "pred_return",
        "note": "P19c locked h30 path expert",
    },
}


def fmt(value: object, digits: int = 6) -> str:
    if value is None or pd.isna(value):
        return "nan"
    return f"{float(value):.{digits}f}"


def pct_rank(values: pd.Series) -> pd.Series:
    return values.rank(method="average", pct=True)


def centered_pct_rank(values: pd.Series) -> pd.Series:
    return pct_rank(values) - 0.5


def markdown_table(data: pd.DataFrame, columns: list[str]) -> str:
    if data.empty:
        return "(empty)"
    lines = ["|" + "|".join(columns) + "|", "|" + "|".join(["---"] * len(columns)) + "|"]
    for _, row in data[columns].iterrows():
        cells = []
        for column in columns:
            value = row[column]
            if isinstance(value, (float, np.floating)):
                cells.append(fmt(value))
            else:
                cells.append(str(value))
        lines.append("|" + "|".join(cells) + "|")
    return "\n".join(lines)


def evaluate_windows(frame: pd.DataFrame, model: str, horizon: int) -> tuple[dict[str, object], pd.DataFrame]:
    rows: list[dict[str, object]] = []
    for origin_date, group in frame.groupby("origin_date", sort=True):
        if len(group) < 3:
            continue
        pred_rank = group["score"].rank(method="average")
        true_rank = group["true_return"].rank(method="average")
        rank_ic = pred_rank.corr(true_rank)
        if pd.isna(rank_ic):
            continue
        side_count = max(1, int(np.floor(len(group) * 0.2)))
        ordered = group.sort_values("score")
        bottom = ordered.head(side_count)
        top = ordered.tail(side_count)
        rows.append(
            {
                "model": model,
                "horizon": horizon,
                "origin_date": origin_date,
                "asset_count": int(len(group)),
                "rank_ic": float(rank_ic),
                "long_short_spread": float(top["true_return"].mean() - bottom["true_return"].mean()),
                "top_mean_true_return": float(top["true_return"].mean()),
                "bottom_mean_true_return": float(bottom["true_return"].mean()),
            }
        )
    window = pd.DataFrame(rows)
    if window.empty:
        raise ValueError(f"No valid windows for {model} h{horizon}")
    summary = {
        "model": model,
        "horizon": horizon,
        "window_count": int(len(window)),
        "valid_rank_ic_count": int(window["rank_ic"].notna().sum()),
        "mean_rankic": float(window["rank_ic"].mean()),
        "median_rankic": float(window["rank_ic"].median()),
        "positive_rate": float((window["rank_ic"] > 0).mean()),
        "rank_ic_ir": float(window["rank_ic"].mean() / window["rank_ic"].std(ddof=0)),
        "long_short": float(window["long_short_spread"].mean()),
        "mean_asset_count": float(window["asset_count"].mean()),
    }
    return summary, window


def load_p15(horizon: int, seed: int, score_col: str = "pred_return") -> pd.DataFrame:
    path = METRICS / f"p15_gpu_tsmixer_personal_watchlist_etf_full_h{horizon}_ctx20_dm128_b4_seed{seed}_directions.csv"
    model = f"p15_gpu_tsmixer_personal_watchlist_etf_full_h{horizon}_ctx20_dm128_b4_seed{seed}"
    data = pd.read_csv(path, low_memory=False)
    data = data[(data["split"] == "test") & (data["model"] == model)].copy()
    data["score"] = data[score_col].astype(float)
    data["component"] = f"p15_h{horizon}_seed{seed}_{score_col}"
    return data[["symbol", "origin_date", "true_return", "score", "component"]]


def load_p16(horizon: int, seed: int, score_col: str = "pred_return") -> pd.DataFrame:
    path = METRICS / f"p16_theme_conditioned_tsmixer_personal_watchlist_etf_full_ctx20_dm128_b4_seed{seed}_directions.csv"
    model = f"p16_theme_conditioned_tsmixer_personal_watchlist_etf_full_ctx20_dm128_b4_seed{seed}_h{horizon}"
    data = pd.read_csv(path, low_memory=False)
    data = data[
        (data["split"] == "test")
        & (data["horizon"] == horizon)
        & (data["model"] == model)
    ].copy()
    data["score"] = data[score_col].astype(float)
    data["component"] = f"p16_h{horizon}_seed{seed}_{score_col}"
    return data[["symbol", "origin_date", "true_return", "score", "component"]]


def load_p18(config: str, horizon: int, seed: int, score_col: str) -> pd.DataFrame:
    path = METRICS / f"{config}_seed{seed}_directions.csv"
    model = f"{config}_seed{seed}_h{horizon}"
    data = pd.read_csv(path, low_memory=False)
    data = data[
        (data["split"] == "test")
        & (data["horizon"] == horizon)
        & (data["model"] == model)
    ].copy()
    data["score"] = data[score_col].astype(float)
    data["component"] = f"{config}_h{horizon}_seed{seed}_{score_col}"
    return data[["symbol", "origin_date", "true_return", "score", "component"]]


def load_p19(config: str, horizon: int, seed: int, score_col: str = "pred_return") -> pd.DataFrame:
    path = METRICS / f"{config}_seed{seed}_directions.csv"
    model = f"{config}_seed{seed}_h{horizon}"
    data = pd.read_csv(path, low_memory=False)
    data = data[
        (data["split"] == "test")
        & (data["horizon"] == horizon)
        & (data["model"] == model)
    ].copy()
    data["score"] = data[score_col].astype(float)
    data["component"] = f"{config}_h{horizon}_seed{seed}_{score_col}"
    return data[["symbol", "origin_date", "true_return", "score", "component"]]


def seed_rank_ensemble(parts: list[pd.DataFrame], model: str) -> pd.DataFrame:
    base: pd.DataFrame | None = None
    score_cols: list[str] = []
    for part in parts:
        component = str(part["component"].iloc[0])
        col = f"score_{len(score_cols)}"
        normalized = part.copy()
        normalized[col] = normalized.groupby("origin_date")["score"].transform(centered_pct_rank)
        normalized = normalized[["symbol", "origin_date", "true_return", col]]
        score_cols.append(col)
        if base is None:
            base = normalized
        else:
            base = base.merge(normalized, on=["symbol", "origin_date", "true_return"], how="inner")
        if base.empty:
            raise ValueError(f"No common rows while building {model}; last component={component}")
    if base is None:
        raise ValueError(f"No parts for {model}")
    base["score"] = base[score_cols].mean(axis=1)
    base["model"] = model
    return base[["model", "symbol", "origin_date", "true_return", "score"]]


def p19_full_configs() -> list[str]:
    configs: set[str] = set()
    pattern = "p19_timesfm_path_tsmixer_personal_watchlist_etf_full_ctx20_dm128_b4_*_seed7_directions.csv"
    for path in METRICS.glob(pattern):
        configs.add(re.sub(r"_seed\d+_directions\.csv$", "", path.stem + ".csv"))
    return sorted(configs)


def p18_full_configs() -> list[str]:
    configs: set[str] = set()
    pattern = "p18_probabilistic_theme_tsmixer_personal_watchlist_etf_full_ctx20_dm128_b4_*_seed7_directions.csv"
    for path in METRICS.glob(pattern):
        configs.add(re.sub(r"_seed\d+_directions\.csv$", "", path.stem + ".csv"))
    return sorted(configs)


def build_component_ensemble(loader: str, config: str, horizon: int, score_col: str, label: str) -> tuple[dict[str, object], pd.DataFrame, pd.DataFrame]:
    parts: list[pd.DataFrame] = []
    for seed in SEEDS:
        if loader == "p15":
            parts.append(load_p15(horizon, seed, score_col))
        elif loader == "p16":
            parts.append(load_p16(horizon, seed, score_col))
        elif loader == "p18":
            parts.append(load_p18(config, horizon, seed, score_col))
        elif loader == "p19":
            parts.append(load_p19(config, horizon, seed, score_col))
        else:
            raise ValueError(f"Unknown loader: {loader}")
    prediction = seed_rank_ensemble(parts, label)
    summary, window = evaluate_windows(prediction, label, horizon)
    summary.update(
        {
            "family": loader.upper(),
            "config": config,
            "score_col": score_col,
            "seed_count": len(SEEDS),
            "selection_scope": "candidate_pool",
        }
    )
    return summary, window, prediction


def build_locked_selection() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    summaries: list[dict[str, object]] = []
    windows: list[pd.DataFrame] = []
    predictions: list[pd.DataFrame] = []
    for horizon, spec in P19C_LOCKED.items():
        label = f"p21c_locked_p19c_seed_rank_ensemble_h{horizon}"
        summary, window, prediction = build_component_ensemble(
            loader=str(spec["loader"]),
            config=str(spec["config"]),
            horizon=horizon,
            score_col=str(spec["score_col"]),
            label=label,
        )
        summary["family"] = str(spec["family"])
        summary["selection_scope"] = "locked_p19c_seed_rank_ensemble"
        summary["selection_reason"] = str(spec["note"])
        summaries.append(summary)
        windows.append(window)
        predictions.append(prediction)
    return pd.DataFrame(summaries), pd.concat(windows, ignore_index=True), pd.concat(predictions, ignore_index=True)


def build_candidate_pool() -> tuple[pd.DataFrame, pd.DataFrame]:
    summaries: list[dict[str, object]] = []
    windows: list[pd.DataFrame] = []
    candidate_specs: list[tuple[str, str, str]] = []
    candidate_specs.extend(("p15", f"p15_h{h}", "pred_return") for h in HORIZONS)
    candidate_specs.extend(("p16", "p16_theme_conditioned_tsmixer_personal_watchlist_etf_full_ctx20_dm128_b4", "pred_return") for _ in [0])
    for config in p18_full_configs():
        for score_col in ["pred_return", "pred_bin_score", "pred_bin_confidence_score"]:
            candidate_specs.append(("p18", config, score_col))
    for config in p19_full_configs():
        candidate_specs.append(("p19", config, "pred_return"))

    seen: set[tuple[str, str, int, str]] = set()
    for horizon in HORIZONS:
        for loader, config, score_col in candidate_specs:
            if loader == "p15" and config != f"p15_h{horizon}":
                continue
            key = (loader, config, horizon, score_col)
            if key in seen:
                continue
            seen.add(key)
            label = f"p21c_{loader}_{score_col}_seed_rank_ensemble_h{horizon}_{config}"
            try:
                summary, window, _ = build_component_ensemble(loader, config, horizon, score_col, label)
            except (FileNotFoundError, ValueError, KeyError):
                continue
            summaries.append(summary)
            windows.append(window)
    return pd.DataFrame(summaries), pd.concat(windows, ignore_index=True) if windows else pd.DataFrame()


def main() -> None:
    locked, locked_windows, locked_predictions = build_locked_selection()
    candidate_pool, candidate_windows = build_candidate_pool()
    if candidate_pool.empty:
        raise SystemExit("No P21c candidates built.")

    exploratory = (
        candidate_pool.sort_values(["horizon", "mean_rankic"], ascending=[True, False])
        .groupby("horizon", as_index=False)
        .head(1)
        .sort_values("horizon")
        .reset_index(drop=True)
    )
    exploratory["selection_scope"] = "exploratory_best_seed_rank_ensemble"
    exploratory["selection_reason"] = "max mean RankIC within P21c candidate pool; test-set exploratory"

    p19c = pd.read_csv(METRICS / "p19c_benchmark_driven_selector_selection.csv")
    p19c_macro = float(p19c["mean_rankic"].mean())
    locked_macro = float(locked["mean_rankic"].mean())
    exploratory_macro = float(exploratory["mean_rankic"].mean())

    summary = pd.DataFrame(
        [
            {
                "model": "P19c reported horizon selector",
                "selection_scope": "reported_baseline",
                "macro_rankic": p19c_macro,
                "delta_vs_p19c": 0.0,
                "note": "mean of multi-seed per-horizon model RankIC",
            },
            {
                "model": "P21c locked P19c seed-rank ensemble",
                "selection_scope": "locked_p19c_seed_rank_ensemble",
                "macro_rankic": locked_macro,
                "delta_vs_p19c": locked_macro - p19c_macro,
                "note": "same P19c horizon choices; average centered cross-sectional ranks across seeds",
            },
            {
                "model": "P21c exploratory best seed-rank ensemble",
                "selection_scope": "exploratory_best_seed_rank_ensemble",
                "macro_rankic": exploratory_macro,
                "delta_vs_p19c": exploratory_macro - p19c_macro,
                "note": "diagnostic upper bound; selected from candidate pool on test metrics",
            },
        ]
    )

    selection = pd.concat([locked, exploratory], ignore_index=True)
    all_windows = pd.concat([locked_windows, candidate_windows], ignore_index=True)

    summary.to_csv(OUT_SUMMARY, index=False)
    selection.to_csv(OUT_SELECTION, index=False)
    candidate_pool.sort_values(["horizon", "mean_rankic"], ascending=[True, False]).to_csv(OUT_CANDIDATES, index=False)
    all_windows.to_csv(OUT_WINDOW, index=False)

    locked_table = locked.sort_values("horizon").copy()
    exploratory_table = exploratory.sort_values("horizon").copy()
    candidates_top = (
        candidate_pool.sort_values(["horizon", "mean_rankic"], ascending=[True, False])
        .groupby("horizon", as_index=False)
        .head(5)
        .sort_values(["horizon", "mean_rankic"], ascending=[True, False])
    )

    lines = [
        "# P21c Rank Ensemble Benchmark",
        "",
        "生成日期：2026-06-03",
        "",
        "## 结论",
        "",
        f"- P19c reported macro RankIC = {fmt(p19c_macro)}。",
        f"- P21c locked seed-rank ensemble macro RankIC = {fmt(locked_macro)}，相对 P19c 提升 = {fmt(locked_macro - p19c_macro)}。",
        f"- P21c exploratory best macro RankIC = {fmt(exploratory_macro)}，但这是候选池测试集选择，只能作为后续训练方向，不作为主结论。",
        "",
        "P21c 的主结果没有改变 P19c 的 horizon 专家选择，只是在每个专家内部把 3 个 seed 的预测转成同日横截面 centered rank 后等权平均。它更像 deployment-time variance reduction，而不是新训练模型。",
        "",
        "## Summary",
        "",
        markdown_table(summary, ["model", "selection_scope", "macro_rankic", "delta_vs_p19c", "note"]),
        "",
        "## Locked P19c Seed-rank Ensemble",
        "",
        markdown_table(
            locked_table,
            [
                "horizon",
                "family",
                "config",
                "mean_rankic",
                "median_rankic",
                "positive_rate",
                "long_short",
                "window_count",
                "selection_reason",
            ],
        ),
        "",
        "## Exploratory Best By Horizon",
        "",
        markdown_table(
            exploratory_table,
            [
                "horizon",
                "family",
                "config",
                "score_col",
                "mean_rankic",
                "median_rankic",
                "positive_rate",
                "long_short",
                "window_count",
            ],
        ),
        "",
        "## Top Candidate Pool",
        "",
        markdown_table(
            candidates_top,
            [
                "horizon",
                "family",
                "config",
                "score_col",
                "mean_rankic",
                "median_rankic",
                "positive_rate",
                "long_short",
                "window_count",
            ],
        ),
        "",
        "## 写报告时的边界",
        "",
        f"P21c 可以写成：在固定 P19c horizon-specialist 架构上，用 seed-level rank ensemble 降低神经训练方差，使 Card C macro RankIC 从 {fmt(p19c_macro)} 提升到 {fmt(locked_macro)}。不要把 exploratory best 写成正式胜利，因为它在候选池中按测试指标重新挑选。",
        "",
        f"Summary CSV：`{OUT_SUMMARY.relative_to(PROJECT_ROOT)}`",
        f"Selection CSV：`{OUT_SELECTION.relative_to(PROJECT_ROOT)}`",
        f"Candidate CSV：`{OUT_CANDIDATES.relative_to(PROJECT_ROOT)}`",
        f"Window RankIC CSV：`{OUT_WINDOW.relative_to(PROJECT_ROOT)}`",
    ]
    OUT_REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Saved summary: {OUT_SUMMARY}")
    print(f"Saved selection: {OUT_SELECTION}")
    print(f"Saved candidates: {OUT_CANDIDATES}")
    print(f"Saved window metrics: {OUT_WINDOW}")
    print(f"Saved report: {OUT_REPORT}")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
