from __future__ import annotations

import csv
import math
import re
from collections import defaultdict
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
METRICS_DIR = PROJECT_ROOT / "results" / "metrics"
SUMMARY_CSV = METRICS_DIR / "p86_transformer_moe_full_comparison_summary.csv"
STABILITY_CSV = METRICS_DIR / "p86_transformer_moe_full_stability.csv"
REPORT_PATH = METRICS_DIR / "p86_transformer_moe_full_comparison_report.md"
HORIZONS = (5, 20, 30)


FAMILY_SPECS = [
    (
        "P86 coarse industry_l1 Transformer-MoE",
        "p86_transformer_moe_full_all_a_*_h5_h20_h30_ctx60_p15s15_dm16_l1_e6_l1_temp0p7_bal0p02_seed*_rankic_summary.csv",
    ),
    (
        "P85 scale=300 selected coarse industry_l1 MoE",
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
    (
        "P60 same-scale single-head PatchTST backfill",
        "p86_baseline_p60_patchtst_all_a_*_h5_h20_h30_ctx60_p15s15_dm16_l1_seed*_rankic_summary.csv",
    ),
]


P30_RIDGE_REFERENCE = {
    "50": {5: 0.067691, 20: 0.068398, 30: 0.057886},
    "100": {5: 0.071898, 20: 0.067057, 30: 0.057399},
    "300": {5: 0.084421, 20: 0.086298, 30: 0.073827},
    "1000": {5: 0.089603, 20: 0.102377, 30: 0.097611},
    "3000": {5: 0.083793, 20: 0.097279, 30: 0.092842},
}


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


def parse_meta(path: Path) -> dict[str, str]:
    name = path.name
    scale = re.search(r"_all_a_(\d+)_", name)
    seed = re.search(r"_seed(\d+)", name)
    return {
        "scale": scale.group(1) if scale else "unknown",
        "seed": seed.group(1) if seed else "unknown",
    }


def macro(values: dict[int, float]) -> float | None:
    parsed = [values[horizon] for horizon in HORIZONS if horizon in values]
    return sum(parsed) / len(parsed) if parsed else None


def read_gate_summary(path: Path) -> dict[str, object]:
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
    return out


def collect_model_rows() -> list[dict[str, object]]:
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
            row: dict[str, object] = {
                "family": family,
                "model": path.name.replace("_rankic_summary.csv", ""),
                **parse_meta(path),
                **read_gate_summary(path),
            }
            for horizon in HORIZONS:
                row[f"h{horizon}"] = values.get(horizon)
            row["macro_rankic"] = macro(values)
            rows.append(row)

    for scale, values in sorted(P30_RIDGE_REFERENCE.items(), key=lambda item: int(item[0])):
        row = {
            "family": "P30 Ridge K-line scale reference",
            "model": f"p30_ridge_scale_{scale}_reference",
            "scale": scale,
            "seed": "reference",
        }
        for horizon in HORIZONS:
            row[f"h{horizon}"] = values.get(horizon)
        row["macro_rankic"] = macro(values)
        rows.append(row)
    return rows


def attach_same_seed_deltas(rows: list[dict[str, object]]) -> None:
    p83: dict[tuple[str, str], float] = {}
    p84: dict[tuple[str, str], float] = {}
    p60: dict[tuple[str, str], float] = {}
    ridge: dict[str, float] = {}
    for row in rows:
        macro_value = row.get("macro_rankic")
        if not isinstance(macro_value, float):
            continue
        family = str(row.get("family", ""))
        key = (str(row.get("scale")), str(row.get("seed")))
        if family.startswith("P83"):
            p83[key] = macro_value
        elif family.startswith("P84"):
            p84[key] = macro_value
        elif family.startswith("P60"):
            p60[key] = macro_value
        elif family.startswith("P30"):
            ridge[str(row.get("scale"))] = macro_value

    for row in rows:
        macro_value = row.get("macro_rankic")
        if not isinstance(macro_value, float):
            continue
        key = (str(row.get("scale")), str(row.get("seed")))
        scale = str(row.get("scale"))
        if key in p83:
            row["delta_vs_p83_same_scale_seed"] = macro_value - p83[key]
        if key in p84:
            row["delta_vs_p84_same_scale_seed"] = macro_value - p84[key]
        if key in p60:
            row["delta_vs_p60_same_scale_seed"] = macro_value - p60[key]
        if scale in ridge:
            row["delta_vs_p30_ridge_same_scale"] = macro_value - ridge[scale]


def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else float("nan")


def std(values: list[float]) -> float:
    if len(values) <= 1:
        return 0.0
    center = mean(values)
    return math.sqrt(sum((value - center) ** 2 for value in values) / (len(values) - 1))


def stability_rows(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    grouped: dict[tuple[str, str], list[dict[str, object]]] = defaultdict(list)
    for row in rows:
        if not str(row.get("family", "")).startswith("P86"):
            continue
        if not isinstance(row.get("macro_rankic"), float):
            continue
        grouped[(str(row.get("scale")), str(row.get("family")))].append(row)

    out: list[dict[str, object]] = []
    for (scale, family), group in sorted(grouped.items(), key=lambda item: (int(item[0][0]), item[0][1])):
        macros = [float(row["macro_rankic"]) for row in group]
        row: dict[str, object] = {
            "scale": scale,
            "family": family,
            "seed_count": len(group),
            "seeds": ",".join(sorted(str(row.get("seed")) for row in group)),
            "macro_mean": mean(macros),
            "macro_std": std(macros),
            "macro_min": min(macros),
            "macro_max": max(macros),
        }
        for horizon in HORIZONS:
            values = [float(r[f"h{horizon}"]) for r in group if isinstance(r.get(f"h{horizon}"), float)]
            row[f"h{horizon}_mean"] = mean(values) if values else None
        for baseline in ("p83", "p84", "p60"):
            key = f"delta_vs_{baseline}_same_scale_seed"
            deltas = [float(r[key]) for r in group if isinstance(r.get(key), float)]
            row[f"{key}_mean"] = mean(deltas) if deltas else None
            row[f"{key}_count"] = len(deltas)
        ridge_deltas = [float(r["delta_vs_p30_ridge_same_scale"]) for r in group if isinstance(r.get("delta_vs_p30_ridge_same_scale"), float)]
        row["delta_vs_p30_ridge_same_scale_mean"] = mean(ridge_deltas) if ridge_deltas else None
        row["delta_vs_p30_ridge_same_scale_count"] = len(ridge_deltas)
        out.append(row)
    return out


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames: list[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        if fieldnames:
            writer.writeheader()
            writer.writerows(rows)


def fmt(value: object) -> str:
    if isinstance(value, float):
        return f"{value:.6f}" if math.isfinite(value) else "nan"
    if value is None:
        return ""
    return str(value)


def table(rows: list[dict[str, object]], columns: list[str]) -> str:
    if not rows:
        return "pending"
    lines = ["| " + " | ".join(columns) + " |", "|" + "|".join(["---"] * len(columns)) + "|"]
    for row in rows:
        lines.append("| " + " | ".join(fmt(row.get(column, "")) for column in columns) + " |")
    return "\n".join(lines)


def baseline_gap_rows(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    p86_keys = {
        (str(row.get("scale")), str(row.get("seed")))
        for row in rows
        if str(row.get("family", "")).startswith("P86")
    }
    families = {
        "P83 same-capacity no-condition MoE": "P83",
        "P84 full-condition industry-aware MoE": "P84",
        "P60 PatchTST date-rank checkpoint": "P60",
    }
    available: dict[tuple[str, str], set[str]] = defaultdict(set)
    for row in rows:
        family = str(row.get("family", ""))
        for long_name, short in families.items():
            if family == long_name:
                available[(str(row.get("scale")), str(row.get("seed")))].add(short)
    out: list[dict[str, object]] = []
    for scale, seed in sorted(p86_keys, key=lambda item: (int(item[0]), item[1])):
        have = available.get((scale, seed), set())
        out.append(
            {
                "scale": scale,
                "seed": seed,
                "P83_same_scale_seed": "yes" if "P83" in have else "missing",
                "P84_same_scale_seed": "yes" if "P84" in have else "missing",
                "P60_same_scale_seed": "yes" if "P60" in have else "missing",
            }
        )
    return out


def main() -> None:
    rows = collect_model_rows()
    attach_same_seed_deltas(rows)
    p86_rows = [row for row in rows if str(row.get("family", "")).startswith("P86")]
    stability = stability_rows(rows)
    write_csv(SUMMARY_CSV, rows)
    write_csv(STABILITY_CSV, stability)

    main_columns = [
        "family",
        "scale",
        "seed",
        "h5",
        "h20",
        "h30",
        "macro_rankic",
        "delta_vs_p83_same_scale_seed",
        "delta_vs_p84_same_scale_seed",
        "delta_vs_p60_same_scale_seed",
        "delta_vs_p30_ridge_same_scale",
    ]
    stability_columns = [
        "scale",
        "seed_count",
        "seeds",
        "h5_mean",
        "h20_mean",
        "h30_mean",
        "macro_mean",
        "macro_std",
        "delta_vs_p83_same_scale_seed_mean",
        "delta_vs_p84_same_scale_seed_mean",
        "delta_vs_p60_same_scale_seed_mean",
        "delta_vs_p30_ridge_same_scale_mean",
    ]
    lines = [
        "# P86 Transformer-MoE Full-Scale Comparison",
        "",
        "This report tracks the selected P86 branch: P60-initialized PatchTST/Transformer backbone plus coarse `industry_l1` soft MoE routing.",
        "",
        "Strict comparison rule: deltas against P83/P84/P60 are reported only when the baseline exists at the same scale and same seed. P30 Ridge is a scale-level reference, not a neural same-seed control.",
        "",
        "## P86 Runs",
        "",
        table(sorted(p86_rows, key=lambda row: (str(row.get("scale")), str(row.get("seed")))), main_columns) if p86_rows else "P86 metrics are pending.",
        "",
        "## P86 Stability",
        "",
        table(stability, stability_columns) if stability else "P86 stability is pending.",
        "",
        "## Baseline Coverage For P86 Keys",
        "",
        table(baseline_gap_rows(rows), ["scale", "seed", "P83_same_scale_seed", "P84_same_scale_seed", "P60_same_scale_seed"]),
        "",
        "## All Available Comparison Rows",
        "",
        table(
            sorted(rows, key=lambda row: (str(row.get("scale")), str(row.get("seed")), str(row.get("family")))),
            main_columns,
        ),
        "",
        "## Interpretation",
        "",
        "- If P86 beats P83 at the same scale/seed, the industry condition improves over a same-capacity no-condition MoE.",
        "- If P86 beats P84 at the same scale/seed, coarse industry routing improves over full metadata routing.",
        "- If P86 beats P60 at the same scale/seed, the MoE head improves over the single-head PatchTST baseline; currently P60 same-scale baselines may be missing for 1000/3000.",
        "- If same-scale baselines are missing, the result is not a strict win claim yet; it becomes a motivation to run baseline backfill.",
        "- Gate entropy/spread should be read as soft routing evidence, not hard industry-expert assignment.",
        "",
        f"CSV summary: `{SUMMARY_CSV.relative_to(PROJECT_ROOT)}`",
        f"Stability CSV: `{STABILITY_CSV.relative_to(PROJECT_ROOT)}`",
    ]
    REPORT_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(REPORT_PATH)


if __name__ == "__main__":
    main()
