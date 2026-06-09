from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
METRICS_DIR = PROJECT_ROOT / "results" / "metrics"
REPORT_PATH = METRICS_DIR / "p84_industry_transformer_moe_report.md"

P60_REFERENCES = [
    {"model": "P60 PatchTST tiny rank-mean ensemble", "h5": 0.110129, "h20": 0.130091, "h30": 0.127746},
    {"model": "P60 PatchTST dm32 rank-mean ensemble", "h5": 0.108277, "h20": 0.134906, "h30": 0.139007},
    {"model": "P44 soft-MoE HGB", "h5": 0.097563, "h20": 0.132125, "h30": 0.119505},
]


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def parse_rankic(path: Path) -> dict[int, float]:
    values: dict[int, float] = {}
    for row in read_csv(path):
        if row.get("split") != "test":
            continue
        try:
            values[int(float(row["horizon"]))] = float(row["mean_rankic"])
        except (KeyError, TypeError, ValueError):
            continue
    return values


def p84_rows() -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for path in sorted(METRICS_DIR.glob("p84_industry_patchtst_moe_from_p60_*_rankic_summary.csv")):
        name = path.name.replace("_rankic_summary.csv", "")
        values = parse_rankic(path)
        if not values:
            continue
        parts = name.split("_")
        scale = next((part for part in parts if part in {"300", "1000", "3000"}), "unknown")
        seed = next((part.replace("seed", "") for part in parts if part.startswith("seed")), "unknown")
        rows.append({"model": name, "scale": scale, "seed": seed, **{f"h{h}": values.get(h) for h in (5, 20, 30)}})
    return rows


def p84_mean_rows(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    grouped: dict[str, dict[int, list[float]]] = defaultdict(lambda: defaultdict(list))
    for row in rows:
        scale = str(row.get("scale", "unknown"))
        for horizon in (5, 20, 30):
            value = row.get(f"h{horizon}")
            if isinstance(value, float):
                grouped[scale][horizon].append(value)
    out: list[dict[str, object]] = []
    for scale, horizons in sorted(grouped.items()):
        out.append(
            {
                "model": "P84 industry Transformer-MoE seed mean",
                "scale": scale,
                **{f"h{h}": sum(values) / len(values) if values else None for h, values in horizons.items()},
            }
        )
    return out


def local_synthetic_smoke_rows() -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for path in sorted(METRICS_DIR.glob("p84_local_synthetic*_rankic_summary.csv")):
        values = parse_rankic(path)
        if not values:
            continue
        run = path.name.replace("_rankic_summary.csv", "")
        status = "p60init_pipeline_only" if "p60init" in run else "pipeline_only"
        rows.append(
            {
                "run": run,
                "status": status,
                **{f"h{horizon}": values.get(horizon) for horizon in (5, 20, 30)},
            }
        )
    return rows


def local_realdata_smoke_rows() -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for path in sorted(METRICS_DIR.glob("p84_local_realdata*_rankic_summary.csv")):
        values = parse_rankic(path)
        if not values:
            continue
        run = path.name.replace("_rankic_summary.csv", "")
        rows.append(
            {
                "run": run,
                "status": "realdata_pipeline_only",
                **{f"h{horizon}": values.get(horizon) for horizon in (5, 20, 30)},
            }
        )
    return rows


def local_condition_ablation_rows() -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for row in read_csv(METRICS_DIR / "p84_local_condition_ablation.csv"):
        rows.append(
            {
                "split": row.get("split"),
                "horizon": row.get("horizon"),
                "p83_nocond_rankic": safe_float(row.get("p83_nocond_rankic")),
                "p84_conditioned_rankic": safe_float(row.get("p84_conditioned_rankic")),
                "delta_p84_minus_p83": safe_float(row.get("delta_p84_minus_p83")),
                "p83_gate_entropy": safe_float(row.get("p83_gate_entropy")),
                "p84_gate_entropy": safe_float(row.get("p84_gate_entropy")),
            }
        )
    return rows


def safe_float(value: object) -> float | None:
    try:
        return float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None


def init_coverage_rows() -> list[dict[str, object]]:
    path = METRICS_DIR / "p84_p60_init_coverage_summary.json"
    if not path.exists():
        return []
    try:
        summary = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return []
    return [
        {
            "checkpoint": Path(str(summary.get("checkpoint", ""))).name,
            "matched_keys": summary.get("matched_key_count"),
            "p60_keys": summary.get("p60_key_count"),
            "p84_keys": summary.get("p84_key_count"),
            "loaded_params": summary.get("loaded_param_count"),
            "ratio_vs_p60": summary.get("loaded_param_ratio_vs_p60"),
            "ratio_vs_p84": summary.get("loaded_param_ratio_vs_p84"),
        }
    ]


def main_selling_point_decision_rows() -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for row in read_csv(METRICS_DIR / "p84_main_selling_point_decision.csv"):
        rows.append(
            {
                "decision": row.get("decision"),
                "reason": row.get("reason"),
                "model": row.get("model"),
                "scale": row.get("scale"),
                "seed": row.get("seed"),
                "p84_macro_rankic": safe_float(row.get("p84_macro_rankic")),
                "p83_reference_macro_rankic": safe_float(row.get("p83_reference_macro_rankic")),
                "p60_best_macro_rankic": safe_float(row.get("p60_best_macro_rankic")),
                "gate_status": row.get("gate_status"),
                "mean_gate_entropy": safe_float(row.get("mean_gate_entropy")),
                "max_gate_spread": safe_float(row.get("max_gate_spread")),
            }
        )
    return rows


def read_gate_highlights() -> list[dict[str, object]]:
    rows = read_csv(METRICS_DIR / "p82_gate_condition_audit_separation.csv")
    filtered = [
        row
        for row in rows
        if (row.get("family", "").startswith("P84") or "p84_" in row.get("run_id", ""))
        and "local_synthetic" not in row.get("run_id", "")
    ]
    filtered.sort(key=lambda row: float(row.get("spread") or 0.0), reverse=True)
    return filtered[:30]


def read_synthetic_gate_highlights() -> list[dict[str, object]]:
    rows = read_csv(METRICS_DIR / "p82_gate_condition_audit_separation.csv")
    filtered = [row for row in rows if "local_synthetic" in row.get("run_id", "")]
    filtered.sort(key=lambda row: float(row.get("spread") or 0.0), reverse=True)
    return filtered[:20]


def read_realdata_gate_highlights() -> list[dict[str, object]]:
    rows = read_csv(METRICS_DIR / "p82_gate_condition_audit_separation.csv")
    filtered = [row for row in rows if "local_realdata" in row.get("run_id", "")]
    filtered.sort(key=lambda row: float(row.get("spread") or 0.0), reverse=True)
    return filtered[:20]


def fmt(value: object) -> str:
    if isinstance(value, float):
        return f"{value:.6f}"
    if value is None:
        return "pending"
    return str(value)


def markdown_table(rows: list[dict[str, object]], columns: list[str]) -> str:
    if not rows:
        return "pending"
    lines = ["| " + " | ".join(columns) + " |", "|" + "|".join(["---"] * len(columns)) + "|"]
    for row in rows:
        lines.append("| " + " | ".join(fmt(row.get(column, "")) for column in columns) + " |")
    return "\n".join(lines)


def main() -> None:
    individual = p84_rows()
    comparison = P60_REFERENCES + p84_mean_rows(individual)
    gate_rows = read_gate_highlights()
    synthetic_rows = local_synthetic_smoke_rows()
    realdata_rows = local_realdata_smoke_rows()
    ablation_rows = local_condition_ablation_rows()
    synthetic_gate_rows = read_synthetic_gate_highlights()
    realdata_gate_rows = read_realdata_gate_highlights()
    init_rows = init_coverage_rows()
    decision_rows = main_selling_point_decision_rows()
    lines = [
        "# P84 Industry-Aware Transformer-MoE Report",
        "",
        "P84 is the planned main MoE selling point: P60-initialized PatchTST backbone + industry/board/regime-conditioned MoE heads.",
        "",
        "Status: official P84 all-A smoke/full metrics are still pending. Local synthetic and real-data rows below are pipeline checks only and must not be used as final all-A research scores.",
        "",
        "## Main Selling Point Decision",
        "",
        markdown_table(
            decision_rows,
            [
                "decision",
                "reason",
                "model",
                "scale",
                "seed",
                "p84_macro_rankic",
                "p83_reference_macro_rankic",
                "p60_best_macro_rankic",
                "gate_status",
                "mean_gate_entropy",
                "max_gate_spread",
            ],
        ),
        "",
        "Decision rows are produced by `scripts/build_p84_main_selling_point_decision.py`. This keeps the paper claim conservative until official all-A P84/P83/gate evidence exists.",
        "",
        "## RankIC Comparison",
        "",
        markdown_table(comparison, ["model", "scale", "h5", "h20", "h30"]),
        "",
        "## P60 Initialization Coverage",
        "",
        markdown_table(
            init_rows,
            ["checkpoint", "matched_keys", "p60_keys", "p84_keys", "loaded_params", "ratio_vs_p60", "ratio_vs_p84"],
        ),
        "",
        "Interpretation: P60 initializes the shared PatchTST representation. The MoE gate, condition embeddings and expert heads are new P84 parameters trained during the MoE run.",
        "",
        "## Individual P84 Runs",
        "",
        markdown_table(individual, ["model", "scale", "seed", "h5", "h20", "h30"]),
        "",
        "## Gate / Industry Specialization Highlights",
        "",
        markdown_table(
            gate_rows,
            [
                "family",
                "run_id",
                "scale",
                "seed",
                "horizon",
                "condition_column",
                "expert",
                "min_condition",
                "min_mean_gate",
                "max_condition",
                "max_mean_gate",
                "spread",
            ],
        ),
        "",
        "## Local Synthetic Pipeline Smoke",
        "",
        markdown_table(synthetic_rows, ["run", "status", "h5", "h20", "h30"]),
        "",
        "Synthetic smoke means the trainer, industry-label merge, MoE gate output and audit pipeline run end-to-end on generated data. It is not an all-A benchmark result.",
        "",
        "## Local Real-Data Pipeline Smoke",
        "",
        markdown_table(realdata_rows, ["run", "status", "h5", "h20", "h30"]),
        "",
        "Real-data smoke uses local yfinance watchlist K-line features. It is closer to market data than synthetic smoke, but it is still not the all-A benchmark and must not be used as the main claim.",
        "",
        "## Local P83/P84 Condition Ablation",
        "",
        markdown_table(
            ablation_rows,
            [
                "split",
                "horizon",
                "p83_nocond_rankic",
                "p84_conditioned_rankic",
                "delta_p84_minus_p83",
                "p83_gate_entropy",
                "p84_gate_entropy",
            ],
        ),
        "",
        "This ablation compares no-condition P60-initialized MoE against industry/theme-conditioned P84 on the same local watchlist smoke. It is useful debugging evidence, not an official all-A claim.",
        "",
        "## Local Synthetic Gate Preview",
        "",
        markdown_table(
            synthetic_gate_rows,
            [
                "family",
                "run_id",
                "horizon",
                "condition_column",
                "expert",
                "min_condition",
                "min_mean_gate",
                "max_condition",
                "max_mean_gate",
                "spread",
            ],
        ),
        "",
        "## Local Real-Data Gate Preview",
        "",
        markdown_table(
            realdata_gate_rows,
            [
                "family",
                "run_id",
                "horizon",
                "condition_column",
                "expert",
                "min_condition",
                "min_mean_gate",
                "max_condition",
                "max_mean_gate",
                "spread",
            ],
        ),
        "",
        "## Claim Rule",
        "",
        "- Strong claim: P84 beats same-scale P60/P83 and shows non-collapsed industry gate specialization.",
        "- Useful mixed claim: P84 is positive but below P60 ensemble, while gate audit reveals interpretable industry/regime expert splits.",
        "- Negative claim: P84 underperforms and gate collapses; use it as evidence that industry MoE requires larger pretraining or better labels.",
        "",
    ]
    REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")
    print(REPORT_PATH)


if __name__ == "__main__":
    main()
