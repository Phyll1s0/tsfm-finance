from __future__ import annotations

import csv
import math
import re
from collections import defaultdict
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
METRICS_DIR = PROJECT_ROOT / "results" / "metrics"
REPORT_PATH = METRICS_DIR / "p87_industry_prior_moe_report.md"
SUMMARY_CSV = METRICS_DIR / "p87_industry_prior_moe_comparison_summary.csv"
STABILITY_CSV = METRICS_DIR / "p87_industry_prior_moe_stability.csv"
HORIZONS = (5, 20, 30)


FAMILY_SPECS = [
    (
        "P87 industry-prior Transformer-MoE",
        "p87_industry_prior_moe_all_a_*_h5_h20_h30_ctx60_p15s15_dm16_l1_e6_*_seed*_rankic_summary.csv",
    ),
    (
        "P87 CPU smoke debug",
        "p87_smoke_prior_debug_rankic_summary.csv",
    ),
    (
        "P86 coarse industry_l1 Transformer-MoE",
        "p86_transformer_moe_full_all_a_*_h5_h20_h30_ctx60_p15s15_dm16_l1_e6_l1_temp0p7_bal0p02_seed*_rankic_summary.csv",
    ),
    (
        "P85 selected coarse industry_l1 MoE",
        "p85_patchtst_moe_gate_tune_all_a_300_h5_h20_h30_ctx60_p15s15_dm16_l1_e6_l1_temp0p7_bal0p02_seed*_rankic_summary.csv",
    ),
    (
        "P84 full-condition industry-aware MoE",
        "p84_industry_patchtst_moe_from_p60_all_a_*_h5_h20_h30_ctx60_p15s15_dm16_l1_e6_*_seed*_rankic_summary.csv",
    ),
    (
        "P83 same-capacity no-condition MoE",
        "p83_patchtst_moe_from_p60_all_a_*_h5_h20_h30_ctx60_p15s15_dm16_l1_e6_seed*_rankic_summary.csv",
    ),
    (
        "P60 PatchTST date-rank checkpoint",
        "p60_patchtst_date_rank_finetune_from_random_all_a_300_h5_h20_h30_ctx60_p15s15_dm16_l1_rw0003_lr2e4_seed*_rankic_summary.csv",
    ),
]


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def safe_float(value: object) -> float | None:
    try:
        parsed = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    return parsed if math.isfinite(parsed) else None


def parse_rankic(path: Path) -> dict[int, float]:
    values: dict[int, float] = {}
    for row in read_csv(path):
        if row.get("split") != "test":
            continue
        try:
            horizon = int(float(row["horizon"]))
        except (KeyError, TypeError, ValueError):
            continue
        value = safe_float(row.get("mean_rankic"))
        if horizon in HORIZONS and value is not None:
            values[horizon] = value
    return values


def parse_meta(path: Path, family: str) -> dict[str, str]:
    name = path.name
    scale = re.search(r"_all_a_(\d+)_", name)
    seed = re.search(r"_seed(\d+)", name)
    variant = ""
    if "p101_condition_adapter_scale_s" in name:
        scale_match = re.search(r"p101_condition_adapter_scale_s([^_]+)", name)
        variant = f"adapter_scale={scale_match.group(1).replace('p', '.')}" if scale_match else "adapter_scale"
    if family == "P87 CPU smoke debug":
        return {"scale": "smoke", "seed": "debug", "run_kind": "smoke", "variant": "smoke"}
    return {
        "scale": scale.group(1) if scale else "unknown",
        "seed": seed.group(1) if seed else "unknown",
        "run_kind": "official",
        "variant": variant,
    }


def p91_family(name: str) -> str:
    if "p91_prior0p001_inverse_sqrt" in name:
        return "P91 prior0p001 inverse_sqrt Transformer-MoE"
    if "p91_prior0p002_inverse_sqrt" in name:
        return "P91 prior0p002 inverse_sqrt Transformer-MoE"
    if "p91_prior0p005_no_balance" in name:
        return "P91 prior0p005 no_balance Transformer-MoE"
    return "P91 route-prior strength sweep Transformer-MoE"


def macro(values: dict[int, float]) -> float | None:
    parsed = [values[horizon] for horizon in HORIZONS if horizon in values]
    return sum(parsed) / len(parsed) if parsed else None


def read_summary(path: Path) -> dict[str, object]:
    summary_path = path.with_name(path.name.replace("_rankic_summary.csv", "_summary.csv"))
    rows = [row for row in read_csv(summary_path) if row.get("split") == "test"]
    if not rows:
        return {}
    first = rows[0]
    out: dict[str, object] = {}
    entropy = safe_float(first.get("mean_gate_entropy"))
    if entropy is not None:
        out["mean_gate_entropy"] = entropy
        out["normalized_gate_entropy"] = entropy / math.log(6)
    expert_weights = [
        value
        for key, raw in first.items()
        if key.startswith("mean_gate_expert_") and (value := safe_float(raw)) is not None
    ]
    if expert_weights:
        out["mean_expert_spread"] = max(expert_weights) - min(expert_weights)
        out["dominant_expert"] = f"expert_{max(range(len(expert_weights)), key=expert_weights.__getitem__)}"
    return out


def collect_rows() -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    seen: set[Path] = set()
    for family, pattern in FAMILY_SPECS:
        for path in sorted(METRICS_DIR.glob(pattern)):
            if path in seen:
                continue
            seen.add(path)
            values = parse_rankic(path)
            if not values:
                continue
            row_family = family
            if family == "P87 industry-prior Transformer-MoE":
                if "p101_condition_adapter_scale" in path.name:
                    row_family = "P101 no-prior adapter-scale sweep Transformer-MoE"
                elif "p96_condition_adapter" in path.name:
                    row_family = "P96 condition-adapter no-prior Transformer-MoE"
                elif "p95b_scale1000" in path.name:
                    row_family = "P95b scale1000 P92 condition-adapter Transformer-MoE"
                elif "p93_" in path.name:
                    row_family = "P93 prior0p002 seed2026 confirm Transformer-MoE"
                elif "p92_" in path.name:
                    row_family = "P92 condition-adapter industry Transformer-MoE"
                elif "p91_" in path.name:
                    row_family = p91_family(path.name)
                elif "entropy_floor" in path.name:
                    row_family = "P90 entropy-guarded weak-prior Transformer-MoE"
                elif "supergroup_prior_weak_inverse_sqrt" in path.name:
                    row_family = "P89 weak balanced industry-prior Transformer-MoE"
                elif (
                    "supergroup_prior_inverse_sqrt" in path.name
                    or "supergroup_prior_inverse_" in path.name
                    or "supergroup_prior_effective" in path.name
                    or "balanced" in path.name
                ):
                    row_family = "P88 balanced industry-prior Transformer-MoE"
            row: dict[str, object] = {
                "family": row_family,
                "model": path.name.replace("_rankic_summary.csv", ""),
                **parse_meta(path, row_family),
                **read_summary(path),
            }
            for horizon in HORIZONS:
                row[f"h{horizon}"] = values.get(horizon)
            row["macro_rankic"] = macro(values)
            rows.append(row)
    return rows


def attach_deltas(rows: list[dict[str, object]]) -> None:
    baselines: dict[str, dict[tuple[str, str], float]] = {
        "p83": {},
        "p84": {},
        "p85": {},
        "p86": {},
        "p60": {},
    }
    for row in rows:
        macro_value = row.get("macro_rankic")
        if not isinstance(macro_value, float):
            continue
        if row.get("run_kind") != "official":
            continue
        family = str(row.get("family", ""))
        key = (str(row.get("scale")), str(row.get("seed")))
        if family.startswith("P83"):
            baselines["p83"][key] = macro_value
        elif family.startswith("P84"):
            baselines["p84"][key] = macro_value
        elif family.startswith("P85"):
            baselines["p85"][key] = macro_value
        elif family.startswith("P86"):
            baselines["p86"][key] = macro_value
        elif family.startswith("P60"):
            baselines["p60"][key] = macro_value
    for row in rows:
        macro_value = row.get("macro_rankic")
        if not isinstance(macro_value, float):
            continue
        if row.get("run_kind") != "official":
            continue
        key = (str(row.get("scale")), str(row.get("seed")))
        for name, mapping in baselines.items():
            if key in mapping:
                row[f"delta_vs_{name}_same_scale_seed"] = macro_value - mapping[key]


def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else float("nan")


def std(values: list[float]) -> float:
    if len(values) <= 1:
        return 0.0
    center = mean(values)
    return math.sqrt(sum((value - center) ** 2 for value in values) / (len(values) - 1))


def stability_rows(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    grouped: dict[tuple[str, str, str], list[dict[str, object]]] = defaultdict(list)
    for row in rows:
        family = str(row.get("family", ""))
        if not (
            family.startswith("P87 industry-prior")
            or family.startswith("P88 balanced")
            or family.startswith("P89 weak balanced")
            or family.startswith("P90 entropy-guarded")
            or family.startswith("P91 ")
            or family.startswith("P92 condition-adapter")
            or family.startswith("P93 prior0p002")
            or family.startswith("P95b scale1000")
            or family.startswith("P96 condition-adapter")
            or family.startswith("P101 no-prior")
        ):
            continue
        if row.get("run_kind") != "official":
            continue
        if not isinstance(row.get("macro_rankic"), float):
            continue
        grouped[(family, str(row.get("scale")), str(row.get("variant", "")))].append(row)
    out: list[dict[str, object]] = []
    for (family, scale, variant), group in sorted(
        grouped.items(),
        key=lambda item: (item[0][0], int(item[0][1]) if item[0][1].isdigit() else 10**9, item[0][2]),
    ):
        macros = [float(row["macro_rankic"]) for row in group]
        item: dict[str, object] = {
            "family": family,
            "scale": scale,
            "variant": variant,
            "seed_count": len(group),
            "seeds": ",".join(sorted(str(row.get("seed")) for row in group)),
            "macro_mean": mean(macros),
            "macro_std": std(macros),
        }
        for horizon in HORIZONS:
            values = [float(row[f"h{horizon}"]) for row in group if isinstance(row.get(f"h{horizon}"), float)]
            item[f"h{horizon}_mean"] = mean(values)
        for metric in [
            "delta_vs_p83_same_scale_seed",
            "delta_vs_p84_same_scale_seed",
            "delta_vs_p85_same_scale_seed",
            "delta_vs_p86_same_scale_seed",
            "delta_vs_p60_same_scale_seed",
            "mean_gate_entropy",
            "mean_expert_spread",
        ]:
            values = [float(row[metric]) for row in group if isinstance(row.get(metric), float)]
            item[f"{metric}_mean"] = mean(values) if values else ""
        out.append(item)
    return out


def fmt(value: object) -> str:
    if value is None or value == "":
        return ""
    if isinstance(value, float):
        return f"{value:.6f}"
    return str(value)


def write_csv(path: Path, rows: list[dict[str, object]], columns: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow({column: row.get(column, "") for column in columns})


def markdown_table(rows: list[dict[str, object]], columns: list[str]) -> list[str]:
    if not rows:
        return ["_No rows yet._"]
    lines = ["| " + " | ".join(columns) + " |", "|" + "|".join(["---"] * len(columns)) + "|"]
    for row in rows:
        lines.append("| " + " | ".join(fmt(row.get(column, "")) for column in columns) + " |")
    return lines


def main() -> None:
    rows = collect_rows()
    attach_deltas(rows)
    rows.sort(key=lambda row: (str(row.get("run_kind")), str(row.get("scale")), str(row.get("seed")), str(row.get("family"))))
    official_p87 = [
        row
        for row in rows
        if str(row.get("family", "")).startswith("P87 industry-prior")
        or str(row.get("family", "")).startswith("P88 balanced")
        or str(row.get("family", "")).startswith("P89 weak balanced")
        or str(row.get("family", "")).startswith("P90 entropy-guarded")
        or str(row.get("family", "")).startswith("P91 ")
        or str(row.get("family", "")).startswith("P92 condition-adapter")
        or str(row.get("family", "")).startswith("P93 prior0p002")
        or str(row.get("family", "")).startswith("P95b scale1000")
        or str(row.get("family", "")).startswith("P96 condition-adapter")
        or str(row.get("family", "")).startswith("P101 no-prior")
    ]
    smoke_p87 = [row for row in rows if str(row.get("family", "")).startswith("P87 CPU smoke")]
    stability = stability_rows(rows)

    comparison_columns = [
        "family",
        "variant",
        "run_kind",
        "scale",
        "seed",
        "h5",
        "h20",
        "h30",
        "macro_rankic",
        "delta_vs_p83_same_scale_seed",
        "delta_vs_p84_same_scale_seed",
        "delta_vs_p85_same_scale_seed",
        "delta_vs_p86_same_scale_seed",
        "mean_gate_entropy",
        "normalized_gate_entropy",
        "mean_expert_spread",
        "dominant_expert",
    ]
    stability_columns = [
        "family",
        "scale",
        "variant",
        "seed_count",
        "seeds",
        "h5_mean",
        "h20_mean",
        "h30_mean",
        "macro_mean",
        "macro_std",
        "delta_vs_p83_same_scale_seed_mean",
        "delta_vs_p84_same_scale_seed_mean",
        "delta_vs_p85_same_scale_seed_mean",
        "delta_vs_p86_same_scale_seed_mean",
        "mean_gate_entropy_mean",
        "mean_expert_spread_mean",
    ]
    write_csv(SUMMARY_CSV, rows, comparison_columns)
    write_csv(STABILITY_CSV, stability, stability_columns)

    lines: list[str] = [
        "# P87/P88/P89/P90/P91/P92/P93/P94 Industry-Prior Transformer-MoE Report",
        "",
        "P87 tests a stricter version of industry-aware Transformer-MoE: six interpretable industry expert priors supervise the soft gate with an auxiliary cross-entropy loss. P88 adds class-balanced route-prior CE to audit whether expert specialization survives imbalanced industry-prior counts. P89 lowers the route-prior weight to test whether specialization can stay useful without hard gate collapse. P90 adds an entropy floor to keep the weak prior interpretable without letting the router become near-deterministic. P91 sweeps weaker route-prior strengths and no-balance routing after P90 to separate prior-strength instability from class-weighting instability. P92 adds a small condition-to-hidden residual adapter so industry information can alter the Transformer representation, not only the final gate. P93 confirms the promising P91 prior=0.002 setting with seed2026 after P92. P94 confirms the P92 condition-to-hidden adapter with seed2026.",
        "",
        "Strict comparison rule: official P87/P88/P89/P90/P91/P92/P93/P94 deltas are reported only against baselines with the same scale and seed. CPU smoke rows prove engineering viability only and must not be used as model-win evidence.",
        "",
        "## Official P87/P88/P89/P90/P91/P92/P93/P94 Runs",
        "",
        *markdown_table(official_p87, comparison_columns),
        "",
        "## Official P87/P88/P89/P90/P91/P92/P93/P94 Stability",
        "",
        *markdown_table(stability, stability_columns),
        "",
        "## CPU Smoke",
        "",
        *markdown_table(smoke_p87, comparison_columns),
        "",
        "## All Comparison Rows",
        "",
        *markdown_table(rows, comparison_columns),
        "",
        "## Interpretation",
        "",
        "- P87/P88/P89/P90/P91/P92/P93/P94 must beat P85 at the same scale/seed to justify replacing ordinary coarse `industry_l1` routing.",
        "- P87/P88/P89/P90/P91/P92/P93/P94 must beat P83/P84 at the same scale/seed to support a main selling point claim.",
        "- P88 should be interpreted as an imbalance audit for P87: lower entropy is not enough unless RankIC remains competitive.",
        "- P89 should be interpreted as a weak-prior rescue branch if P87/P88 make the gate too deterministic.",
        "- P90 should be interpreted as an entropy-guarded rescue branch: it is useful only if it restores RankIC while keeping gate entropy meaningfully above P87 collapse.",
        "- P91 should be interpreted as a tuning audit, not a new main model, until at least two seeds beat P85 under the same protocol.",
        "- P92 should be interpreted as the first industry-representation adapter branch: it is useful only if industry-specific hidden residuals improve RankIC and preserve soft routing.",
        "- P93 should be interpreted as the third-seed confirmation for the best P91 prior strength, not as a separate architecture.",
        "- P94 should be interpreted as the third-seed confirmation for P92 condition-to-hidden adapter; its seed2026 run is aggregated into the P92 stability row.",
        "- Lower gate entropy is useful only if RankIC does not collapse; expert specialization alone is not enough.",
        f"- CSV summary: `{SUMMARY_CSV.relative_to(PROJECT_ROOT)}`",
        f"- Stability CSV: `{STABILITY_CSV.relative_to(PROJECT_ROOT)}`",
    ]
    REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {REPORT_PATH}")
    print(f"wrote {SUMMARY_CSV}")
    print(f"wrote {STABILITY_CSV}")


if __name__ == "__main__":
    main()
