from __future__ import annotations

import csv
import math
import re
from collections import defaultdict
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
METRICS_DIR = PROJECT_ROOT / "results" / "metrics"
REPORT_PATH = METRICS_DIR / "p84_main_selling_point_decision_report.md"
CSV_PATH = METRICS_DIR / "p84_main_selling_point_decision.csv"

HORIZONS = (5, 20, 30)
P60_REFERENCES = [
    {
        "family": "P60 PatchTST tiny rank-mean ensemble",
        "model": "p60_patchtst_tiny_rank_mean_ensemble",
        "scale": "300",
        "seed": "ensemble",
        "h5": 0.110129,
        "h20": 0.130091,
        "h30": 0.127746,
    },
    {
        "family": "P60 PatchTST dm32 rank-mean ensemble",
        "model": "p60_patchtst_dm32_rank_mean_ensemble",
        "scale": "300",
        "seed": "ensemble",
        "h5": 0.108277,
        "h20": 0.134906,
        "h30": 0.139007,
    },
]


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames: list[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def parse_rankic_summary(path: Path) -> dict[int, float]:
    values: dict[int, float] = {}
    for row in read_csv(path):
        if row.get("split") != "test":
            continue
        try:
            horizon = int(float(row["horizon"]))
            value = float(row["mean_rankic"])
        except (KeyError, TypeError, ValueError):
            continue
        if horizon in HORIZONS and math.isfinite(value):
            values[horizon] = value
    return values


def parse_scale_seed(path: Path) -> tuple[str, str]:
    name = path.name
    scale_match = re.search(r"_all_a_(\d+)_", name)
    seed_match = re.search(r"_seed(\d+)", name)
    return (
        scale_match.group(1) if scale_match else "unknown",
        seed_match.group(1) if seed_match else "unknown",
    )


def macro(row: dict[str, object]) -> float | None:
    values: list[float] = []
    for horizon in HORIZONS:
        value = row.get(f"h{horizon}")
        if isinstance(value, float) and math.isfinite(value):
            values.append(value)
    return sum(values) / len(values) if values else None


def model_rows(family: str, pattern: str) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for path in sorted(METRICS_DIR.glob(pattern)):
        scale, seed = parse_scale_seed(path)
        values = parse_rankic_summary(path)
        if not values:
            continue
        row: dict[str, object] = {
            "family": family,
            "model": path.name.replace("_rankic_summary.csv", ""),
            "scale": scale,
            "seed": seed,
        }
        for horizon in HORIZONS:
            row[f"h{horizon}"] = values.get(horizon)
        row["macro_rankic"] = macro(row)
        rows.append(row)
    return rows


def all_model_rows() -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    rows.extend(model_rows("P84 industry-aware P60-init Transformer-MoE", "p84_industry_patchtst_moe_from_p60_all_a_*_rankic_summary.csv"))
    rows.extend(model_rows("P83 no-condition P60-init Transformer-MoE", "p83_patchtst_moe_from_p60_all_a_*_rankic_summary.csv"))
    rows.extend(model_rows("P81 plain Transformer-MoE", "p81_patchtst_moe_all_a_*_rankic_summary.csv"))
    rows.extend(model_rows("P82 multi-scale conditioned Transformer-MoE", "p82_multiscale_conditioned_moe_all_a_*_rankic_summary.csv"))
    for row in P60_REFERENCES:
        copied = dict(row)
        copied["macro_rankic"] = macro(copied)
        rows.append(copied)
    return rows


def group_mean(rows: list[dict[str, object]], family: str, scale: str, seed: str | None = None) -> float | None:
    values = []
    for row in rows:
        if row.get("family") != family or str(row.get("scale")) != scale:
            continue
        if seed is not None and str(row.get("seed")) != seed:
            continue
        value = row.get("macro_rankic")
        if isinstance(value, float) and math.isfinite(value):
            values.append(value)
    return sum(values) / len(values) if values else None


def best_scale_mean(rows: list[dict[str, object]], family: str, scale: str) -> float | None:
    values = []
    for row in rows:
        if row.get("family") != family or str(row.get("scale")) != scale:
            continue
        value = row.get("macro_rankic")
        if isinstance(value, float) and math.isfinite(value):
            values.append(value)
    return max(values) if values else None


def p84_official_gate_status() -> dict[str, object]:
    separation_rows = [
        row
        for row in read_csv(METRICS_DIR / "p82_gate_condition_audit_separation.csv")
        if "p84_industry_patchtst_moe_from_p60_all_a" in row.get("run_id", "")
    ]
    summary_rows = [
        row
        for row in read_csv(METRICS_DIR / "p82_gate_condition_audit_summary.csv")
        if "p84_industry_patchtst_moe_from_p60_all_a" in row.get("run_id", "")
        and row.get("condition_column") == "ALL"
    ]
    max_spread = max((safe_float(row.get("spread")) or 0.0 for row in separation_rows), default=None)
    entropies = [safe_float(row.get("mean_gate_entropy")) for row in summary_rows]
    entropies = [value for value in entropies if value is not None and math.isfinite(value)]
    mean_entropy = sum(entropies) / len(entropies) if entropies else None
    gate_expert_count = max(
        (
            int(key.rsplit("_", 2)[1]) + 1
            for row in summary_rows
            for key in row
            if key.startswith("gate_expert_") and key.endswith("_mean")
            and safe_float(row.get(key)) is not None
        ),
        default=0,
    )
    max_entropy = math.log(gate_expert_count) if gate_expert_count > 1 else None
    normalized_entropy = (
        mean_entropy / max_entropy
        if mean_entropy is not None and max_entropy is not None and max_entropy > 0
        else None
    )
    if max_spread is None and mean_entropy is None:
        status = "pending_official_gate_audit"
    elif (normalized_entropy or 0.0) < 0.20:
        status = "collapsed_or_too_weak"
    elif (max_spread or 0.0) >= 0.06:
        status = "clear_noncollapsed_specialization"
    elif (max_spread or 0.0) >= 0.03:
        status = "noncollapsed_but_weak_condition_separation"
    elif normalized_entropy is not None:
        status = "noncollapsed_but_weak_condition_separation"
    else:
        status = "collapsed_or_too_weak"
    return {
        "gate_status": status,
        "official_gate_rows": len(summary_rows),
        "official_separation_rows": len(separation_rows),
        "mean_gate_entropy": mean_entropy,
        "normalized_gate_entropy": normalized_entropy,
        "gate_expert_count": gate_expert_count if gate_expert_count else None,
        "max_gate_spread": max_spread,
    }


def safe_float(value: object) -> float | None:
    try:
        parsed = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    return parsed if math.isfinite(parsed) else None


def p84_decision_rows(rows: list[dict[str, object]], gate: dict[str, object]) -> list[dict[str, object]]:
    p84_rows = [row for row in rows if row.get("family") == "P84 industry-aware P60-init Transformer-MoE"]
    if not p84_rows:
        return [
            {
                "decision": "PENDING_OFFICIAL",
                "reason": "no official P84 all-A rankic summary found",
                **gate,
            }
        ]
    out: list[dict[str, object]] = []
    for row in p84_rows:
        scale = str(row.get("scale"))
        seed = str(row.get("seed"))
        p84_macro = safe_float(row.get("macro_rankic"))
        p83_same_seed = group_mean(rows, "P83 no-condition P60-init Transformer-MoE", scale, seed)
        p83_same_scale = group_mean(rows, "P83 no-condition P60-init Transformer-MoE", scale)
        p60_best = best_scale_mean(rows, "P60 PatchTST dm32 rank-mean ensemble", scale)
        if p60_best is None:
            p60_best = best_scale_mean(rows, "P60 PatchTST tiny rank-mean ensemble", scale)
        p83_ref = p83_same_seed if p83_same_seed is not None else p83_same_scale
        beats_p83 = p83_ref is not None and p84_macro is not None and p84_macro > p83_ref
        close_to_p60 = p60_best is not None and p84_macro is not None and p84_macro >= p60_best - 0.02
        beats_p60 = p60_best is not None and p84_macro is not None and p84_macro > p60_best
        gate_status = str(gate.get("gate_status", "pending_official_gate_audit"))
        gate_clear = gate_status == "clear_noncollapsed_specialization"
        if p84_macro is None:
            decision = "PENDING_OFFICIAL"
            reason = "P84 row exists but macro RankIC cannot be parsed"
        elif gate_status == "pending_official_gate_audit":
            decision = "PENDING_GATE_AUDIT"
            reason = "P84 official RankIC exists but official gate audit is missing"
        elif p83_ref is None:
            decision = "PENDING_P83_COMPARISON"
            reason = "P84 official RankIC and gate audit exist, but same-capacity P83 no-condition comparison is missing"
        elif beats_p60 and beats_p83 and gate_clear:
            decision = "STRONG_MAIN_SELLING_POINT"
            reason = "beats P60/P83 same-scale evidence and has clear gate specialization"
        elif beats_p83 and close_to_p60 and gate_clear:
            decision = "POSITIVE_MAIN_CANDIDATE"
            reason = "beats P83 and stays close to P60 while gate specialization is clear"
        elif p84_macro > 0 and gate_clear:
            decision = "USEFUL_ENHANCEMENT_BRANCH"
            reason = "positive RankIC and interpretable gate, but not strong enough to replace P60"
        elif p84_macro > 0:
            decision = "MIXED_DIAGNOSTIC_BRANCH"
            reason = "positive RankIC but gate evidence is weak or collapsed"
        else:
            decision = "NEGATIVE_BRANCH"
            reason = "official P84 RankIC is not positive"
        out.append(
            {
                "decision": decision,
                "reason": reason,
                "model": row.get("model"),
                "scale": scale,
                "seed": seed,
                "p84_macro_rankic": p84_macro,
                "p83_reference_macro_rankic": p83_ref,
                "p60_best_macro_rankic": p60_best,
                "beats_p83": beats_p83,
                "beats_p60": beats_p60,
                "close_to_p60_minus_0p02": close_to_p60,
                **gate,
            }
        )
    return out


def fmt(value: object) -> str:
    if isinstance(value, float):
        return f"{value:.6f}" if math.isfinite(value) else "nan"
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


def build_report(rows: list[dict[str, object]], decisions: list[dict[str, object]]) -> None:
    model_preview = sorted(
        rows,
        key=lambda row: (str(row.get("family")), str(row.get("scale")), str(row.get("seed"))),
    )
    lines = [
        "# P84 Main Selling Point Decision",
        "",
        "This is a strict evidence gate for deciding whether industry-aware Transformer-MoE can become the paper's main selling point.",
        "",
        "## Decision",
        "",
        markdown_table(
            decisions,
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
                "normalized_gate_entropy",
                "max_gate_spread",
            ],
        ),
        "",
        "## Model Evidence",
        "",
        markdown_table(
            model_preview,
            ["family", "model", "scale", "seed", "h5", "h20", "h30", "macro_rankic"],
        ),
        "",
        "## Claim Rule",
        "",
        "- Main selling point requires official all-A P84 RankIC, same-scale P83/P60 comparison, and official non-collapsed gate specialization.",
        "- Gate specialization is deliberately strict: a tiny condition spread is treated as weak evidence, even if the average gate entropy is high.",
        "- Local synthetic or watchlist smoke can verify the pipeline, but it cannot prove the all-A research claim.",
        "- If P84 is positive but below P60, use it as an interpretable enhancement branch unless gate evidence and same-scale deltas are exceptionally strong.",
        "",
        f"CSV: `{CSV_PATH.relative_to(PROJECT_ROOT)}`",
        "",
    ]
    REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    rows = all_model_rows()
    gate = p84_official_gate_status()
    decisions = p84_decision_rows(rows, gate)
    write_csv(CSV_PATH, decisions)
    build_report(rows, decisions)
    print(REPORT_PATH)


if __name__ == "__main__":
    main()
