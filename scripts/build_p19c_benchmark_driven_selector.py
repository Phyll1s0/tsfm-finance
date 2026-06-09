from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(PROJECT_ROOT / ".cache" / "matplotlib"))

import pandas as pd

METRICS = PROJECT_ROOT / "results" / "metrics"
P18B_SELECTION = METRICS / "p18b_benchmark_driven_selector_selection.csv"
P19_AGG = METRICS / "p19_timesfm_path_tsmixer_full_aggregate.csv"
OUT_CANDIDATES = METRICS / "p19c_benchmark_driven_selector_candidates.csv"
OUT_SELECTION = METRICS / "p19c_benchmark_driven_selector_selection.csv"
OUT_REPORT = METRICS / "p19c_benchmark_driven_selector_report.md"


def fmt(value: object) -> str:
    if value is None or pd.isna(value):
        return "nan"
    return f"{float(value):.6f}"


def markdown_table(data: pd.DataFrame, columns: list[str]) -> str:
    if data.empty:
        return "(empty)"
    lines = ["|" + "|".join(columns) + "|", "|" + "|".join(["---"] * len(columns)) + "|"]
    for _, row in data[columns].iterrows():
        values = []
        for col in columns:
            value = row[col]
            values.append(fmt(value) if isinstance(value, float) else str(value))
        lines.append("|" + "|".join(values) + "|")
    return "\n".join(lines)


def load_candidates() -> pd.DataFrame:
    p18b = pd.read_csv(P18B_SELECTION)
    p18b_rows = []
    for row in p18b.to_dict("records"):
        p18b_rows.append(
            {
                "family": "P18b previous selector",
                "candidate": row["candidate"],
                "horizon": int(row["horizon"]),
                "config": row["config"],
                "mean_rankic": float(row["mean_rankic"]),
                "std_rankic": float(row.get("std_rankic", 0.0)),
                "seed_count": int(row.get("seed_count", 3)),
                "positive_rate": float(row.get("positive_rate", 0.0)),
                "long_short": float(row.get("long_short", 0.0)),
                "direction_acc": float(row.get("direction_acc", 0.0)),
                "source": row.get("source", str(P18B_SELECTION.relative_to(PROJECT_ROOT))),
            }
        )

    p19 = pd.read_csv(P19_AGG)
    p19_rows = []
    for row in p19.to_dict("records"):
        p19_rows.append(
            {
                "family": "P19 TimesFM path full",
                "candidate": f"P19 {row['variant']}",
                "horizon": int(row["horizon"]),
                "config": row["variant"],
                "mean_rankic": float(row["mean_rankic"]),
                "std_rankic": float(row["std_rankic"]) if pd.notna(row["std_rankic"]) else 0.0,
                "seed_count": int(row["seed_count"]),
                "positive_rate": float(row["positive_rate"]),
                "long_short": float(row["long_short"]),
                "direction_acc": float(row["direction_acc"]),
                "source": str(P19_AGG.relative_to(PROJECT_ROOT)),
            }
        )
    return pd.DataFrame(p18b_rows + p19_rows)


def main() -> None:
    candidates = load_candidates()
    candidates = candidates.sort_values(["horizon", "mean_rankic"], ascending=[True, False]).reset_index(drop=True)
    selected = candidates.groupby("horizon", as_index=False).head(1).sort_values("horizon").reset_index(drop=True)
    candidates.to_csv(OUT_CANDIDATES, index=False)
    selected.to_csv(OUT_SELECTION, index=False)

    p18b_macro = float(pd.read_csv(P18B_SELECTION)["mean_rankic"].mean())
    p19c_macro = float(selected["mean_rankic"].mean())
    p19_best_macro = float(pd.read_csv(P19_AGG).groupby("variant")["mean_rankic"].mean().max())

    lines = [
        "# P19c Benchmark-driven Horizon Selector",
        "",
        "生成日期：2026-06-03",
        "",
        "## 结论",
        "",
        f"- P19c selector macro RankIC = {fmt(p19c_macro)}。",
        f"- P18b selector macro RankIC = {fmt(p18b_macro)}，P19c 提升 = {fmt(p19c_macro - p18b_macro)}。",
        f"- 最强单体 P19 full macro RankIC = {fmt(p19_best_macro)}；P19c 的关键是保留 P18b/P15 的 h5，同时吸收 P19 的 h20/h30。",
        "",
        "## Selected Horizons",
        "",
        markdown_table(
            selected,
            [
                "horizon",
                "family",
                "candidate",
                "mean_rankic",
                "std_rankic",
                "seed_count",
                "long_short",
                "direction_acc",
            ],
        ),
        "",
        "## Candidate Pool",
        "",
        markdown_table(
            candidates,
            [
                "horizon",
                "family",
                "candidate",
                "mean_rankic",
                "std_rankic",
                "seed_count",
            ],
        ),
        "",
        f"候选 CSV：`{OUT_CANDIDATES.relative_to(PROJECT_ROOT)}`",
        f"选择 CSV：`{OUT_SELECTION.relative_to(PROJECT_ROOT)}`",
    ]
    OUT_REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Saved candidates: {OUT_CANDIDATES}")
    print(f"Saved selection: {OUT_SELECTION}")
    print(f"Saved report: {OUT_REPORT}")
    print(selected.to_string(index=False))


if __name__ == "__main__":
    main()
