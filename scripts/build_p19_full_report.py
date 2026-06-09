from __future__ import annotations

import os
import re
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(PROJECT_ROOT / ".cache" / "matplotlib"))

import numpy as np
import pandas as pd

METRICS = PROJECT_ROOT / "results" / "metrics"
P19_PATTERN = "p19_timesfm_path_tsmixer_personal_watchlist_etf_full_*_rankic_summary.csv"
P18B_SELECTION = METRICS / "p18b_benchmark_driven_selector_selection.csv"
OUT_CANDIDATES = METRICS / "p19_timesfm_path_tsmixer_full_candidates.csv"
OUT_AGG = METRICS / "p19_timesfm_path_tsmixer_full_aggregate.csv"
OUT_REPORT = METRICS / "p19_timesfm_path_tsmixer_full_report.md"


def parse_model(model: str) -> tuple[str, int, int] | None:
    match = re.search(r"_seed(\d+)_h(\d+)$", model)
    if not match:
        return None
    variant = model[: match.start()]
    seed = int(match.group(1))
    horizon = int(match.group(2))
    return variant, seed, horizon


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


def load_p19() -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for path in sorted(METRICS.glob(P19_PATTERN)):
        data = pd.read_csv(path)
        for record in data.to_dict("records"):
            parsed = parse_model(str(record.get("model", "")))
            if parsed is None:
                continue
            variant, seed, horizon = parsed
            rows.append(
                {
                    "variant": variant,
                    "seed": seed,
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
    return pd.DataFrame(rows)


def load_p18b() -> pd.DataFrame:
    return pd.read_csv(P18B_SELECTION)[["horizon", "candidate", "mean_rankic"]].rename(
        columns={"candidate": "p18b_candidate", "mean_rankic": "p18b_mean_rankic"}
    )


def main() -> None:
    p19 = load_p19()
    if p19.empty:
        raise SystemExit("No P19 full rankic summaries found.")
    p18b = load_p18b()
    p19 = p19.merge(p18b, on="horizon", how="left")
    p19["delta_vs_p18b"] = p19["mean_rankic"] - p19["p18b_mean_rankic"]
    p19.to_csv(OUT_CANDIDATES, index=False)

    agg = (
        p19.groupby(["variant", "horizon"], as_index=False)
        .agg(
            mean_rankic=("mean_rankic", "mean"),
            std_rankic=("mean_rankic", "std"),
            seed_count=("seed", "nunique"),
            positive_rate=("positive_rate", "mean"),
            long_short=("long_short", "mean"),
            direction_acc=("direction_acc", "mean"),
            p18b_mean_rankic=("p18b_mean_rankic", "first"),
            p18b_candidate=("p18b_candidate", "first"),
        )
    )
    agg["delta_vs_p18b"] = agg["mean_rankic"] - agg["p18b_mean_rankic"]
    macro = (
        agg.groupby("variant", as_index=False)
        .agg(
            macro_rankic=("mean_rankic", "mean"),
            macro_delta_vs_p18b=("delta_vs_p18b", "mean"),
            mean_long_short=("long_short", "mean"),
            mean_direction_acc=("direction_acc", "mean"),
            min_seed_count=("seed_count", "min"),
        )
    )
    pivot = agg.pivot_table(index="variant", columns="horizon", values="mean_rankic", aggfunc="first")
    for horizon in [5, 20, 30]:
        macro[f"h{horizon}_rankic"] = macro["variant"].map(pivot[horizon].to_dict())
    macro = macro.sort_values("macro_rankic", ascending=False).reset_index(drop=True)
    best_horizon = (
        agg.sort_values(["horizon", "mean_rankic"], ascending=[True, False])
        .groupby("horizon", as_index=False)
        .head(1)
        .sort_values("horizon")
    )
    agg.to_csv(OUT_AGG, index=False)

    lines = [
        "# P19 TimesFM-style Path TSMixer Full Report",
        "",
        "生成日期：2026-06-03",
        "",
        "## 结论",
        "",
        (
            f"- P19 full 最佳 macro RankIC = {fmt(macro.iloc[0]['macro_rankic'])}，"
            f"相对 P18b selector 平均差值 = {fmt(macro.iloc[0]['macro_delta_vs_p18b'])}。"
        ),
        "- P19 full 的中长线明显强于 pilot，说明 return-path 目标确实在 h20/h30 上有潜力；但 h5 仍是主要短板。",
        "- 是否替代 P18b 要看 full 聚合后的 macro 是否超过 0.037833，以及 h5 损失是否可接受。",
        "",
        "## Macro By Variant",
        "",
        markdown_table(
            macro,
            [
                "variant",
                "macro_rankic",
                "macro_delta_vs_p18b",
                "h5_rankic",
                "h20_rankic",
                "h30_rankic",
                "mean_long_short",
                "mean_direction_acc",
                "min_seed_count",
            ],
        ),
        "",
        "## Best By Horizon",
        "",
        markdown_table(
            best_horizon,
            [
                "horizon",
                "variant",
                "mean_rankic",
                "std_rankic",
                "seed_count",
                "p18b_mean_rankic",
                "delta_vs_p18b",
                "p18b_candidate",
            ],
        ),
        "",
        f"候选明细 CSV：`{OUT_CANDIDATES.relative_to(PROJECT_ROOT)}`",
        f"聚合 CSV：`{OUT_AGG.relative_to(PROJECT_ROOT)}`",
    ]
    OUT_REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Saved candidates: {OUT_CANDIDATES}")
    print(f"Saved aggregate: {OUT_AGG}")
    print(f"Saved report: {OUT_REPORT}")
    print(macro.to_string(index=False))


if __name__ == "__main__":
    main()
