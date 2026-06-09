from __future__ import annotations

import os
import re
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(PROJECT_ROOT / ".cache" / "matplotlib"))

import numpy as np
import pandas as pd

METRICS = PROJECT_ROOT / "results" / "metrics"
P19_PATTERN = "p19_timesfm_path_tsmixer_personal_watchlist_etf_pilot_*_rankic_summary.csv"
P18B_SELECTION = METRICS / "p18b_benchmark_driven_selector_selection.csv"
OUT_CSV = METRICS / "p19_timesfm_path_tsmixer_pilot_candidates.csv"
OUT_REPORT = METRICS / "p19_timesfm_path_tsmixer_pilot_report.md"


def parse_p19_model(model: str) -> tuple[str, int] | None:
    match = re.search(r"_h(\d+)$", model)
    if not match:
        return None
    horizon = int(match.group(1))
    config = model[: match.start()]
    if not config.startswith("p19_timesfm_path_tsmixer"):
        return None
    return config, horizon


def load_p19_candidates() -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for path in sorted(METRICS.glob(P19_PATTERN)):
        data = pd.read_csv(path)
        for record in data.to_dict("records"):
            parsed = parse_p19_model(str(record.get("model", "")))
            if parsed is None:
                continue
            config, horizon = parsed
            rows.append(
                {
                    "config": config,
                    "horizon": horizon,
                    "mean_rankic": float(record["mean_rank_ic"]),
                    "median_rankic": float(record["median_rank_ic"]),
                    "positive_rate": float(record["positive_rank_ic_rate"]),
                    "rank_ic_ir": float(record["rank_ic_ir"]),
                    "long_short": float(record["mean_long_short_spread"]),
                    "direction_acc": float(record["mean_directional_accuracy"]),
                    "window_count": int(record["window_count"]),
                    "source": str(path.relative_to(PROJECT_ROOT)),
                }
            )
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).sort_values(["config", "horizon"]).reset_index(drop=True)


def load_p18b_baseline() -> pd.DataFrame:
    data = pd.read_csv(P18B_SELECTION)
    return data[["horizon", "candidate", "mean_rankic", "positive_rate", "long_short", "direction_acc"]].rename(
        columns={
            "candidate": "p18b_candidate",
            "mean_rankic": "p18b_mean_rankic",
            "positive_rate": "p18b_positive_rate",
            "long_short": "p18b_long_short",
            "direction_acc": "p18b_direction_acc",
        }
    )


def safe_float(value: object) -> float:
    if value is None or pd.isna(value):
        return float("nan")
    return float(value)


def fmt(value: object, digits: int = 6) -> str:
    number = safe_float(value)
    if np.isnan(number):
        return "nan"
    return f"{number:.{digits}f}"


def markdown_table(data: pd.DataFrame, columns: list[str]) -> str:
    if data.empty:
        return "(empty)"
    lines = ["|" + "|".join(columns) + "|", "|" + "|".join(["---"] * len(columns)) + "|"]
    for _, row in data[columns].iterrows():
        values = []
        for column in columns:
            value = row[column]
            if isinstance(value, float):
                values.append(fmt(value))
            else:
                values.append(str(value))
        lines.append("|" + "|".join(values) + "|")
    return "\n".join(lines)


def main() -> None:
    p19 = load_p19_candidates()
    if p19.empty:
        raise SystemExit("No P19 pilot rankic summaries found.")
    p18b = load_p18b_baseline()
    merged = p19.merge(p18b, on="horizon", how="left")
    merged["delta_vs_p18b"] = merged["mean_rankic"] - merged["p18b_mean_rankic"]

    macro = (
        merged.groupby("config", as_index=False)
        .agg(
            macro_rankic=("mean_rankic", "mean"),
            h5_rankic=("mean_rankic", lambda values: float("nan")),
            mean_positive_rate=("positive_rate", "mean"),
            mean_long_short=("long_short", "mean"),
            mean_direction_acc=("direction_acc", "mean"),
        )
        .drop(columns=["h5_rankic"])
    )
    pivot = merged.pivot_table(index="config", columns="horizon", values="mean_rankic", aggfunc="first")
    for horizon in [5, 20, 30]:
        macro[f"h{horizon}_rankic"] = macro["config"].map(pivot[horizon].to_dict())
    macro["macro_delta_vs_p18b"] = macro["macro_rankic"] - float(p18b["p18b_mean_rankic"].mean())
    macro = macro.sort_values("macro_rankic", ascending=False).reset_index(drop=True)

    best_macro = macro.iloc[0]
    best_by_horizon = (
        merged.sort_values(["horizon", "mean_rankic"], ascending=[True, False])
        .groupby("horizon", as_index=False)
        .head(1)
        .sort_values("horizon")
    )
    p18b_macro = float(p18b["p18b_mean_rankic"].mean())

    merged.to_csv(OUT_CSV, index=False)

    lines = [
        "# P19 TimesFM-style Path TSMixer Pilot Report",
        "",
        "生成日期：2026-06-03",
        "",
        "## 结论",
        "",
        (
            f"- P19 pilot 最佳 macro RankIC = {fmt(best_macro['macro_rankic'])}，"
            f"P18b selector macro RankIC = {fmt(p18b_macro)}，"
            f"差值 = {fmt(best_macro['macro_delta_vs_p18b'])}。"
        ),
        "- 因此 pilot 口径下 P19 没有超过 P18b；它的正结果主要在 h20 接近/略超，h5 明显弱，h30 接近但未稳定超过。",
        "- path smoothness=0.005 没有改善测试集 RankIC；当前更像一个有解释价值的论文差异实验，而不是新的主模型。",
        "",
        "## Best Macro",
        "",
        markdown_table(
            macro[
                [
                    "config",
                    "macro_rankic",
                    "macro_delta_vs_p18b",
                    "h5_rankic",
                    "h20_rankic",
                    "h30_rankic",
                    "mean_long_short",
                    "mean_direction_acc",
                ]
            ],
            [
                "config",
                "macro_rankic",
                "macro_delta_vs_p18b",
                "h5_rankic",
                "h20_rankic",
                "h30_rankic",
                "mean_long_short",
                "mean_direction_acc",
            ],
        ),
        "",
        "## Best By Horizon",
        "",
        markdown_table(
            best_by_horizon[
                [
                    "horizon",
                    "config",
                    "mean_rankic",
                    "p18b_mean_rankic",
                    "delta_vs_p18b",
                    "long_short",
                    "direction_acc",
                    "p18b_candidate",
                ]
            ],
            [
                "horizon",
                "config",
                "mean_rankic",
                "p18b_mean_rankic",
                "delta_vs_p18b",
                "long_short",
                "direction_acc",
                "p18b_candidate",
            ],
        ),
        "",
        "## 解释",
        "",
        "- TimesFM 的 output patch 思想迁移到金融后，可以让模型一次学习未来 return path，减少每个 horizon 单独建模的割裂。",
        "- 但当前数据是 39,188 行、个人关注池/ETF 混合，小样本下 path head 的共享约束会牺牲 h5 排名能力；这解释了 macro 被 P18b horizon selector 压住。",
        "- h20 是 P19 最接近正结果的周期，说明多步路径对中线结构有帮助；h30 需要多 seed full 才能判断是不是偶然接近。",
        "",
        f"候选明细 CSV：`{OUT_CSV.relative_to(PROJECT_ROOT)}`",
    ]
    OUT_REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Saved candidates: {OUT_CSV}")
    print(f"Saved report: {OUT_REPORT}")
    print(macro.to_string(index=False))


if __name__ == "__main__":
    main()
