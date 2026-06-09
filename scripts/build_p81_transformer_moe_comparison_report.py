from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
METRICS_DIR = PROJECT_ROOT / "results" / "metrics"
REPORT_PATH = METRICS_DIR / "p81_transformer_moe_scale_comparison_report.md"
GATE_AUDIT_REPORT = METRICS_DIR / "p82_gate_condition_audit_report.md"


P30_RIDGE_SCALE = {
    50: {5: 0.067691, 20: 0.068398, 30: 0.057886},
    100: {5: 0.071898, 20: 0.067057, 30: 0.057399},
    300: {5: 0.084421, 20: 0.086298, 30: 0.073827},
    1000: {5: 0.089603, 20: 0.102377, 30: 0.097611},
    3000: {5: 0.083793, 20: 0.097279, 30: 0.092842},
}

P60_PAPER_REFERENCES = {
    "P60 PatchTST tiny rank-mean ensemble": {5: 0.110129, 20: 0.130091, 30: 0.127746},
    "P60 PatchTST dm32 rank-mean ensemble": {5: 0.108277, 20: 0.134906, 30: 0.139007},
}


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def parse_rankic_summary(path: Path) -> dict[int, float]:
    values: dict[int, float] = {}
    for row in read_csv(path):
        if row.get("split") != "test":
            continue
        try:
            values[int(float(row["horizon"]))] = float(row["mean_rankic"])
        except (KeyError, TypeError, ValueError):
            continue
    return values


def mean_by_horizon(paths: list[Path]) -> dict[int, float]:
    buckets: dict[int, list[float]] = defaultdict(list)
    for path in paths:
        for horizon, value in parse_rankic_summary(path).items():
            buckets[horizon].append(value)
    return {horizon: sum(values) / len(values) for horizon, values in sorted(buckets.items()) if values}


def p81_rows() -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    patterns = [
        ("P81 PatchTST-MoE", "p81_patchtst_moe_*_rankic_summary.csv"),
        ("P83 P60-initialized PatchTST-MoE", "p83_patchtst_moe_from_p60_*_rankic_summary.csv"),
        ("P84 industry-aware P60-initialized PatchTST-MoE", "p84_industry_patchtst_moe_from_p60_*_rankic_summary.csv"),
        ("P82 multi-scale conditioned MoE", "p82_multiscale_conditioned_moe_*_rankic_summary.csv"),
    ]
    for family, pattern in patterns:
        for path in sorted(METRICS_DIR.glob(pattern)):
            name = path.name.replace("_rankic_summary.csv", "")
            parts = name.split("_")
            scale = next((part for part in parts if part in {"50", "100", "300", "1000", "3000"}), "unknown")
            seed = next((part.replace("seed", "") for part in parts if part.startswith("seed")), "unknown")
            values = parse_rankic_summary(path)
            if values:
                rows.append(
                    {
                        "family": family,
                        "model": name,
                        "scale": scale,
                        "seed": seed,
                        **{f"h{h}": values.get(h) for h in (5, 20, 30)},
                    }
                )
    return rows


def p81_aggregated_rows(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    grouped: dict[tuple[str, str], dict[int, list[float]]] = defaultdict(lambda: defaultdict(list))
    for row in rows:
        family = str(row.get("family", "P81 PatchTST-MoE"))
        scale = str(row["scale"])
        for horizon in (5, 20, 30):
            value = row.get(f"h{horizon}")
            if isinstance(value, float):
                grouped[(family, scale)][horizon].append(value)
    result: list[dict[str, object]] = []
    for (family, scale), horizon_values in sorted(grouped.items(), key=lambda item: (str(item[0][0]), str(item[0][1]))):
        result.append(
            {
                "model": f"{family} seed mean",
                "scale": scale,
                "h5": mean_or_none(horizon_values.get(5, [])),
                "h20": mean_or_none(horizon_values.get(20, [])),
                "h30": mean_or_none(horizon_values.get(30, [])),
            }
        )
    return result


def mean_or_none(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def p60_seed_mean_rows() -> list[dict[str, object]]:
    specs = [
        (
            "P60 tiny seed mean",
            "p60_patchtst_tiny_robust_all_a_300_h5_h20_h30_ctx60_p15s15_dm16_l1_seed*_rankic_summary.csv",
        ),
        (
            "P60 dm32 seed mean",
            "p60_patchtst_capacity_dm32_l1_rank0_e1_all_a_300_h5_h20_h30_ctx60_p15s15_seed*_rankic_summary.csv",
        ),
    ]
    rows: list[dict[str, object]] = []
    for label, pattern in specs:
        values = mean_by_horizon(sorted(METRICS_DIR.glob(pattern)))
        if values:
            rows.append({"model": label, "scale": 300, **{f"h{h}": values.get(h) for h in (5, 20, 30)}})
    return rows


def p44_soft_moe_rows() -> list[dict[str, object]]:
    path = METRICS_DIR / "p44_soft_moe_summary.csv"
    values: dict[int, float] = {}
    for row in read_csv(path):
        if row.get("model") != "soft_moe_hgb":
            continue
        try:
            values[int(float(row["horizon"]))] = float(row["raw_rankic_mean"])
        except (KeyError, TypeError, ValueError):
            continue
    if not values:
        return []
    return [{"model": "P44 soft-MoE HGB", "scale": 1000, **{f"h{h}": values.get(h) for h in (5, 20, 30)}}]


def markdown_table(rows: list[dict[str, object]], columns: list[str]) -> str:
    lines = ["| " + " | ".join(columns) + " |", "|" + "|".join(["---"] * len(columns)) + "|"]
    for row in rows:
        values = []
        for col in columns:
            value = row.get(col)
            if isinstance(value, float):
                values.append(f"{value:.6f}")
            elif value is None:
                values.append("pending")
            else:
                values.append(str(value))
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines)


def main() -> None:
    p81 = p81_rows()
    p81_agg = p81_aggregated_rows(p81)
    p30_rows = [
        {"model": "P30 Ridge scale baseline", "scale": scale, **{f"h{h}": values.get(h) for h in (5, 20, 30)}}
        for scale, values in sorted(P30_RIDGE_SCALE.items())
    ]
    p60_refs = [
        {"model": model, "scale": 300, **{f"h{h}": values.get(h) for h in (5, 20, 30)}}
        for model, values in P60_PAPER_REFERENCES.items()
    ]
    comparison = p30_rows + p44_soft_moe_rows() + p60_seed_mean_rows() + p60_refs + p81_agg
    lines = [
        "# P81/P82 Transformer-MoE Scale Comparison",
        "",
        "This report compares the new Transformer-MoE branches against the earlier scale-effect and MoE evidence.",
        "",
        "## Main Comparison",
        "",
        markdown_table(comparison, ["model", "scale", "h5", "h20", "h30"]),
        "",
        "## P81/P82 Individual Runs",
        "",
        markdown_table(p81, ["family", "model", "scale", "seed", "h5", "h20", "h30"]) if p81 else "P81/P82 runs are pending.",
        "",
        "## Interpretation Template",
        "",
        "- If P81 improves over same-capacity P60 PatchTST, the MoE idea successfully migrated from tabular experts to Transformer experts.",
        "- If P83 improves over P81, initializing from the final P60 backbone is a better migration route than training MoE from scratch.",
        "- If P84 improves over P83 and shows industry gate separation, Transformer-MoE can become a main selling point.",
        "- If P82 improves over P81, multi-scale patches and condition-aware gates add value beyond plain soft-MoE heads.",
        f"- P82 gate specialization should be checked with `{GATE_AUDIT_REPORT.relative_to(PROJECT_ROOT)}`.",
        "- If P81 is positive but below P60 rank-mean ensemble, it is a diagnostic/ablation branch rather than the default model.",
        "- If P81 gate weights collapse to one expert or RankIC is weak, the paper should say tabular MoE benefits do not automatically transfer to Transformer without stronger industry labels or larger pretraining.",
        "",
    ]
    REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")
    print(REPORT_PATH)


if __name__ == "__main__":
    main()
