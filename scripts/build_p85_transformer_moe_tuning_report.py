from __future__ import annotations

import csv
import math
import re
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
METRICS_DIR = PROJECT_ROOT / "results" / "metrics"
REPORT_PATH = METRICS_DIR / "p85_transformer_moe_tuning_report.md"
CSV_PATH = METRICS_DIR / "p85_transformer_moe_tuning_summary.csv"
STABILITY_CSV_PATH = METRICS_DIR / "p85_transformer_moe_variant_stability.csv"
HORIZONS = (5, 20, 30)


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
    out: dict[int, float] = {}
    for row in read_csv(path):
        if row.get("split") != "test":
            continue
        try:
            horizon = int(float(row["horizon"]))
        except (KeyError, TypeError, ValueError):
            continue
        value = safe_float(row.get("mean_rankic"))
        if horizon in HORIZONS and value is not None:
            out[horizon] = value
    return out


def macro(values: dict[int, float]) -> float | None:
    parsed = [values[horizon] for horizon in HORIZONS if horizon in values]
    return sum(parsed) / len(parsed) if parsed else None


def parse_meta(name: str) -> dict[str, str]:
    scale = re.search(r"_all_a_(\d+)_", name)
    seed = re.search(r"_seed(\d+)", name)
    variant = re.search(r"_e\d+_([^_]+(?:_[^_]+)*?)_temp", name)
    temp = re.search(r"_temp([^_]+)_bal", name)
    balance = re.search(r"_bal([^_]+)(?:_cdrop|_hgate|_seed)", name)
    condition_dropout = re.search(r"_cdrop([^_]+)(?:_hgate|_seed)", name)
    horizon_specific_gate = "1" if re.search(r"_hgate1_seed", name) else "0"
    return {
        "scale": scale.group(1) if scale else "unknown",
        "seed": seed.group(1) if seed else "unknown",
        "variant": variant.group(1) if variant else "baseline_or_unknown",
        "temperature": (temp.group(1).replace("p", ".") if temp else ""),
        "balance_weight": (balance.group(1).replace("p", ".") if balance else ""),
        "condition_dropout": (condition_dropout.group(1).replace("p", ".") if condition_dropout else "0"),
        "horizon_specific_gate": horizon_specific_gate,
    }


def model_rows(label: str, pattern: str) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for path in sorted(METRICS_DIR.glob(pattern)):
        values = parse_rankic(path)
        if not values:
            continue
        meta = parse_meta(path.name)
        summary = read_test_summary(path.with_name(path.name.replace("_rankic_summary.csv", "_summary.csv")))
        row: dict[str, object] = {
            "family": label,
            "model": path.name.replace("_rankic_summary.csv", ""),
            **meta,
            **summary,
        }
        for horizon in HORIZONS:
            row[f"h{horizon}"] = values.get(horizon)
        row["macro_rankic"] = macro(values)
        rows.append(row)
    return rows


def read_test_summary(path: Path) -> dict[str, object]:
    rows = [row for row in read_csv(path) if row.get("split") == "test"]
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


def attach_baseline_deltas(rows: list[dict[str, object]]) -> None:
    p83_by_scale_seed: dict[tuple[str, str], float] = {}
    p84_by_scale_seed: dict[tuple[str, str], float] = {}
    for row in rows:
        macro_value = row.get("macro_rankic")
        if not isinstance(macro_value, float):
            continue
        scale = str(row.get("scale", "unknown"))
        seed = str(row.get("seed", "unknown"))
        family = str(row.get("family", ""))
        if family.startswith("P83"):
            p83_by_scale_seed[(scale, seed)] = macro_value
        elif family.startswith("P84"):
            p84_by_scale_seed[(scale, seed)] = macro_value

    for row in rows:
        macro_value = row.get("macro_rankic")
        if not isinstance(macro_value, float):
            continue
        scale = str(row.get("scale", "unknown"))
        seed = str(row.get("seed", "unknown"))
        key = (scale, seed)
        if key in p83_by_scale_seed:
            row["delta_vs_p83"] = macro_value - p83_by_scale_seed[key]
        if key in p84_by_scale_seed:
            row["delta_vs_p84"] = macro_value - p84_by_scale_seed[key]
        if str(row.get("family", "")).startswith("P85"):
            delta_p83 = row.get("delta_vs_p83")
            delta_p84 = row.get("delta_vs_p84")
            horizons = [row.get(f"h{horizon}") for horizon in HORIZONS]
            positive_horizons = sum(1 for value in horizons if isinstance(value, float) and value > 0)
            if not isinstance(delta_p83, float) or not isinstance(delta_p84, float):
                row["keep_status"] = "needs_same_seed_baseline"
            elif delta_p83 > 0 and delta_p84 > 0 and positive_horizons == len(HORIZONS):
                row["keep_status"] = "keep_candidate"
            elif delta_p83 > 0 and positive_horizons >= 2:
                row["keep_status"] = "watch_candidate"
            else:
                row["keep_status"] = "drop_or_recheck"
        else:
            row["keep_status"] = "baseline"


def best_p85_rows(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    best: dict[str, dict[str, object]] = {}
    for row in rows:
        if not str(row.get("family", "")).startswith("P85"):
            continue
        macro_value = row.get("macro_rankic")
        if not isinstance(macro_value, float):
            continue
        scale = str(row.get("scale", "unknown"))
        if scale not in best or macro_value > float(best[scale].get("macro_rankic") or -999):
            best[scale] = row
    return [best[scale] for scale in sorted(best)]


def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else float("nan")


def std(values: list[float]) -> float:
    if len(values) <= 1:
        return 0.0
    center = mean(values)
    return math.sqrt(sum((value - center) ** 2 for value in values) / (len(values) - 1))


def p85_variant_stability_rows(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    grouped: dict[tuple[str, str, str, str, str, str], list[dict[str, object]]] = {}
    for row in rows:
        if not str(row.get("family", "")).startswith("P85"):
            continue
        macro_value = row.get("macro_rankic")
        if not isinstance(macro_value, float):
            continue
        key = (
            str(row.get("scale", "unknown")),
            str(row.get("variant", "unknown")),
            str(row.get("temperature", "")),
            str(row.get("balance_weight", "")),
            str(row.get("condition_dropout", "0")),
            str(row.get("horizon_specific_gate", "0")),
        )
        grouped.setdefault(key, []).append(row)

    out: list[dict[str, object]] = []
    for key, group_rows in grouped.items():
        scale, variant, temperature, balance_weight, condition_dropout, horizon_specific_gate = key
        macros = [float(row["macro_rankic"]) for row in group_rows if isinstance(row.get("macro_rankic"), float)]
        h_values = {
            f"h{horizon}_mean": mean(
                [float(row[f"h{horizon}"]) for row in group_rows if isinstance(row.get(f"h{horizon}"), float)]
            )
            for horizon in HORIZONS
        }
        same_seed_rows = [
            row for row in group_rows if isinstance(row.get("delta_vs_p83"), float) and isinstance(row.get("delta_vs_p84"), float)
        ]
        p83_rows = [row for row in group_rows if isinstance(row.get("delta_vs_p83"), float)]
        p84_rows = [row for row in group_rows if isinstance(row.get("delta_vs_p84"), float)]
        p83_deltas = [float(row["delta_vs_p83"]) for row in p83_rows]
        p84_deltas = [float(row["delta_vs_p84"]) for row in p84_rows]
        statuses = [str(row.get("keep_status", "")) for row in group_rows]
        out.append(
            {
                "scale": scale,
                "variant": variant,
                "temperature": temperature,
                "balance_weight": balance_weight,
                "condition_dropout": condition_dropout,
                "horizon_specific_gate": horizon_specific_gate,
                "seed_count": len(group_rows),
                "seeds": ",".join(sorted(str(row.get("seed", "unknown")) for row in group_rows)),
                "macro_mean": mean(macros),
                "macro_std": std(macros),
                "macro_min": min(macros) if macros else float("nan"),
                "macro_max": max(macros) if macros else float("nan"),
                **h_values,
                "same_seed_baseline_count": len(same_seed_rows),
                "missing_same_seed_baseline_count": len(group_rows) - len(same_seed_rows),
                "p83_baseline_count": len(p83_rows),
                "missing_p83_baseline_count": len(group_rows) - len(p83_rows),
                "p84_baseline_count": len(p84_rows),
                "missing_p84_baseline_count": len(group_rows) - len(p84_rows),
                "delta_vs_p83_mean": mean(p83_deltas) if p83_deltas else None,
                "delta_vs_p84_mean": mean(p84_deltas) if p84_deltas else None,
                "keep_count": statuses.count("keep_candidate"),
                "watch_count": statuses.count("watch_candidate"),
                "needs_baseline_count": statuses.count("needs_same_seed_baseline"),
                "drop_count": statuses.count("drop_or_recheck"),
            }
        )
    out.sort(
        key=lambda row: (
            str(row.get("scale")),
            -float(row.get("macro_mean") or -999),
            str(row.get("variant")),
            str(row.get("temperature")),
        )
    )
    return out


def main() -> None:
    rows: list[dict[str, object]] = []
    rows.extend(model_rows("P85 condition/gate tuned MoE", "p85_patchtst_moe_gate_tune_*_rankic_summary.csv"))
    rows.extend(model_rows("P84 industry-aware MoE", "p84_industry_patchtst_moe_from_p60_all_a_*_rankic_summary.csv"))
    rows.extend(model_rows("P83 no-condition MoE", "p83_patchtst_moe_from_p60_all_a_*_rankic_summary.csv"))
    attach_baseline_deltas(rows)
    rows.sort(key=lambda row: (str(row.get("scale")), -float(row.get("macro_rankic") or -999), str(row.get("family"))))
    write_csv(CSV_PATH, rows)
    best_rows = best_p85_rows(rows)
    stability_rows = p85_variant_stability_rows(rows)
    write_csv(STABILITY_CSV_PATH, stability_rows)
    lines = [
        "# P85 Transformer-MoE Tuning Report",
        "",
        "This report compares condition ablations and gate-temperature sweeps against P84/P83 on the same all-A smoke protocol.",
        "",
        "## Best P85 Branches",
        "",
        table(
            best_rows,
            [
                "scale",
                "seed",
                "variant",
                "temperature",
                "balance_weight",
                "condition_dropout",
                "horizon_specific_gate",
                "h5",
                "h20",
                "h30",
                "macro_rankic",
                "mean_gate_entropy",
                "normalized_gate_entropy",
                "mean_expert_spread",
                "delta_vs_p83",
                "delta_vs_p84",
                "keep_status",
            ],
        ),
        "",
        "## Variant Stability",
        "",
        table(
            stability_rows,
            [
                "scale",
                "variant",
                "temperature",
                "condition_dropout",
                "horizon_specific_gate",
                "seed_count",
                "seeds",
                "macro_mean",
                "macro_std",
                "macro_min",
                "macro_max",
                "same_seed_baseline_count",
                "missing_same_seed_baseline_count",
                "p83_baseline_count",
                "missing_p83_baseline_count",
                "p84_baseline_count",
                "missing_p84_baseline_count",
                "delta_vs_p83_mean",
                "delta_vs_p84_mean",
                "keep_count",
                "needs_baseline_count",
                "drop_count",
            ],
        ),
        "",
        "## Full Comparison",
        "",
        table(
            rows,
            [
                "family",
                "scale",
                "seed",
                "variant",
                "temperature",
                "balance_weight",
                "condition_dropout",
                "horizon_specific_gate",
                "h5",
                "h20",
                "h30",
                "macro_rankic",
                "mean_gate_entropy",
                "normalized_gate_entropy",
                "mean_expert_spread",
                "delta_vs_p83",
                "delta_vs_p84",
                "keep_status",
            ],
        ),
        "",
        "Decision rule: keep a tuning branch only if it improves macro RankIC over both P83 and P84 on the same scale and same seed, while keeping all horizons positive. Branches without same-seed baselines are marked needs_same_seed_baseline, not negative evidence.",
        "",
        f"CSV: `{CSV_PATH.relative_to(PROJECT_ROOT)}`",
        f"Stability CSV: `{STABILITY_CSV_PATH.relative_to(PROJECT_ROOT)}`",
        "",
    ]
    REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")
    print(REPORT_PATH)


if __name__ == "__main__":
    main()
