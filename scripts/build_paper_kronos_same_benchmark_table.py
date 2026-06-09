from __future__ import annotations

from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
METRICS_DIR = PROJECT_ROOT / "results" / "metrics"

SOURCE = METRICS_DIR / "p64_all_a_300_h12_n24_same_window_leaderboard_summary.csv"
OUT_CSV = METRICS_DIR / "paper_kronos_same_benchmark_h12_table.csv"
OUT_MD = METRICS_DIR / "paper_kronos_same_benchmark_h12_table.md"


MODEL_LABELS = {
    "reversal_40": "Reversal-40 factor",
    "p63_kline_ridge_h12": "Ridge K-line h12",
    "reversal_5": "Reversal-5 factor",
    "p63_dlinear_h12": "DLinear h12",
    "NeoQuasar/Kronos-small": "Kronos-small public checkpoint",
    "p63_patchtst_tiny_seed2026": "PatchTST h12 retrained",
    "NeoQuasar/Kronos-base": "Kronos-base public checkpoint",
}

PROTOCOLS = {
    "reversal_40": "same-window factor",
    "p63_kline_ridge_h12": "same-window retrained",
    "reversal_5": "same-window factor",
    "p63_dlinear_h12": "same-window retrained",
    "NeoQuasar/Kronos-small": "same-window direct transfer",
    "p63_patchtst_tiny_seed2026": "same-window retrained",
    "NeoQuasar/Kronos-base": "same-window direct transfer",
}

ORDER = list(MODEL_LABELS)


def pct_delta(value: float, anchor: float) -> float:
    return 100.0 * (value - anchor) / abs(anchor)


def main() -> None:
    summary = pd.read_csv(SOURCE)
    subset = summary[summary["model"].isin(ORDER)].copy()
    subset["sort_key"] = subset["model"].map({name: idx for idx, name in enumerate(ORDER)})
    subset = subset.sort_values("sort_key")

    anchors = subset.set_index("model")["mean_rank_ic"].to_dict()
    kronos_small = float(anchors["NeoQuasar/Kronos-small"])
    kronos_base = float(anchors["NeoQuasar/Kronos-base"])

    table = pd.DataFrame(
        {
            "model": subset["model"].map(MODEL_LABELS),
            "protocol": subset["model"].map(PROTOCOLS),
            "windows": subset["valid_rank_ic_count"].astype(int),
            "mean_rankic": subset["mean_rank_ic"],
            "positive_rankic_rate": subset["positive_rank_ic_rate"],
            "rankic_ir": subset["rank_ic_ir"],
            "long_short_spread": subset["mean_long_short_spread"],
            "delta_vs_kronos_small_pct": subset["mean_rank_ic"].map(lambda x: pct_delta(float(x), kronos_small)),
            "delta_vs_kronos_base_pct": subset["mean_rank_ic"].map(lambda x: pct_delta(float(x), kronos_base)),
        }
    )
    table.to_csv(OUT_CSV, index=False)

    lines = [
        "# Paper Kronos Same-Benchmark h12 Table",
        "",
        "All rows are recomputed on the same all-A 300 h12 Kronos-matched windows from P64.",
        "",
        "| model | protocol | windows | mean RankIC | positive rate | IR | long-short spread | delta vs Kronos-small | delta vs Kronos-base |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in table.to_dict("records"):
        lines.append(
            "| {model} | {protocol} | {windows} | {rankic:.6f} | {pos:.2%} | {ir:.3f} | {spread:.6f} | {dsmall:+.1f}% | {dbase:+.1f}% |".format(
                model=row["model"],
                protocol=row["protocol"],
                windows=int(row["windows"]),
                rankic=float(row["mean_rankic"]),
                pos=float(row["positive_rankic_rate"]),
                ir=float(row["rankic_ir"]),
                spread=float(row["long_short_spread"]),
                dsmall=float(row["delta_vs_kronos_small_pct"]),
                dbase=float(row["delta_vs_kronos_base_pct"]),
            )
        )
    OUT_MD.write_text("\n".join(lines), encoding="utf-8")
    print(table.to_string(index=False))
    print(f"wrote {OUT_CSV}")
    print(f"wrote {OUT_MD}")


if __name__ == "__main__":
    main()
