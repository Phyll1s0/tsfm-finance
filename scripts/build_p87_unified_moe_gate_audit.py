from __future__ import annotations

import argparse
import csv
import math
import re
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
METRICS_DIR = PROJECT_ROOT / "results" / "metrics"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Unified gate audit for P84/P85/P86/P87 Transformer-MoE direction files."
    )
    parser.add_argument(
        "--patterns",
        nargs="+",
        default=[
            "p87_industry_prior_moe*_directions.csv",
            "p87_smoke_prior_debug_directions.csv",
            "p86_transformer_moe_full*_directions.csv",
            "p85_patchtst_moe_gate_tune_all_a_300_h5_h20_h30_ctx60_p15s15_dm16_l1_e6_l1_temp0p7_bal0p02_seed*_directions.csv",
            "p84_industry_patchtst_moe_from_p60_all_a_300*_directions.csv",
        ],
    )
    parser.add_argument(
        "--condition-columns",
        nargs="+",
        default=["industry_supergroup", "industry_l1", "industry_l2", "industry_expert_name"],
    )
    parser.add_argument("--split", default="test")
    parser.add_argument("--min-rows", type=int, default=200)
    parser.add_argument(
        "--output-prefix",
        default=str(METRICS_DIR / "p87_unified_moe_gate_audit"),
    )
    return parser.parse_args()


def safe_float(value: str | None) -> float | None:
    if value is None or value == "":
        return None
    try:
        parsed = float(value)
    except ValueError:
        return None
    return parsed if math.isfinite(parsed) else None


def average_ranks(values: list[float]) -> list[float]:
    indexed = sorted((value, idx) for idx, value in enumerate(values))
    ranks = [0.0 for _ in values]
    i = 0
    while i < len(indexed):
        j = i + 1
        while j < len(indexed) and indexed[j][0] == indexed[i][0]:
            j += 1
        rank = (i + j - 1) / 2.0 + 1.0
        for _, idx in indexed[i:j]:
            ranks[idx] = rank
        i = j
    return ranks


def pearson(xs: list[float], ys: list[float]) -> float:
    if len(xs) < 2 or len(xs) != len(ys):
        return math.nan
    mean_x = sum(xs) / len(xs)
    mean_y = sum(ys) / len(ys)
    num = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys))
    den_x = math.sqrt(sum((x - mean_x) ** 2 for x in xs))
    den_y = math.sqrt(sum((y - mean_y) ** 2 for y in ys))
    if den_x <= 0 or den_y <= 0:
        return math.nan
    return num / (den_x * den_y)


def spearman(xs: list[float], ys: list[float]) -> float:
    if len(xs) < 3 or len(xs) != len(ys):
        return math.nan
    return pearson(average_ranks(xs), average_ranks(ys))


def entropy(weights: list[float]) -> float:
    return -sum(weight * math.log(max(weight, 1e-12)) for weight in weights)


def gate_index(column: str) -> int:
    try:
        return int(column.rsplit("_", 1)[1])
    except ValueError:
        return 10_000


def gate_columns(fieldnames: list[str] | None) -> list[str]:
    if not fieldnames:
        return []
    return sorted([name for name in fieldnames if name.startswith("gate_expert_")], key=gate_index)


def parse_run(path: Path) -> dict[str, str]:
    name = path.name
    scale_match = re.search(r"_all_a_(\d+)_", name)
    seed_match = re.search(r"_seed(\d+)", name)
    if name.startswith("p87_industry_prior_moe"):
        if "p101_condition_adapter_scale" in name:
            family = "P101 no-prior adapter-scale sweep MoE"
            scale_match = re.search(r"p101_condition_adapter_scale_s([^_]+)", name)
            variant = f"adapter_scale={scale_match.group(1).replace('p', '.')}" if scale_match else "adapter_scale_sweep"
        elif "p96_condition_adapter" in name:
            family = "P96 condition-adapter no-prior MoE"
            variant = "condition_adapter_no_prior"
        elif "p95b_scale1000" in name:
            family = "P95b scale1000 P92 condition-adapter MoE"
            variant = "condition_adapter_scale1000"
        elif "p93_" in name:
            family = "P93 prior0p002 seed2026 confirm MoE"
            variant = "prior0p002_seed2026_confirm"
        elif "p92_" in name:
            family = "P92 condition-adapter industry MoE"
            variant = "condition_adapter"
        elif "p91_" in name:
            if "p91_prior0p001_inverse_sqrt" in name:
                family = "P91 prior0p001 inverse_sqrt MoE"
                variant = "prior0p001_inverse_sqrt"
            elif "p91_prior0p002_inverse_sqrt" in name:
                family = "P91 prior0p002 inverse_sqrt MoE"
                variant = "prior0p002_inverse_sqrt"
            elif "p91_prior0p005_no_balance" in name:
                family = "P91 prior0p005 no_balance MoE"
                variant = "prior0p005_no_balance"
            else:
                family = "P91 route-prior strength sweep MoE"
                variant = "route_prior_strength_sweep"
        elif "entropy_floor" in name:
            family = "P90 entropy-guarded weak-prior MoE"
            variant = "entropy_guarded_weak_prior"
        elif "supergroup_prior_weak_inverse_sqrt" in name:
            family = "P89 weak balanced industry-prior MoE"
            variant = "weak_balanced_prior"
        elif (
            "supergroup_prior_inverse_sqrt" in name
            or "supergroup_prior_inverse_" in name
            or "supergroup_prior_effective" in name
            or "balanced" in name
        ):
            family = "P88 balanced industry-prior MoE"
            variant_match = re.search(r"supergroup_prior_([^_]+(?:_[^_]+)?)_temp", name)
            variant = f"balanced_{variant_match.group(1)}" if variant_match else "balanced_prior"
        else:
            family = "P87 industry-prior MoE"
            variant = "industry_prior"
    elif name.startswith("p87_smoke"):
        family = "P87 CPU smoke"
        variant = "smoke"
    elif name.startswith("p86_"):
        family = "P86 coarse industry_l1 MoE"
        variant = "coarse_l1"
    elif name.startswith("p85_"):
        family = "P85 selected coarse industry_l1 MoE" if "_l1_temp0p7_" in name else "P85 tuned MoE"
        variant_match = re.search(r"_e\d+_(.+?)_temp", name)
        variant = variant_match.group(1) if variant_match else "unknown"
    elif name.startswith("p84_"):
        family = "P84 full-condition MoE"
        variant = "full_condition"
    elif name.startswith("p83_"):
        family = "P83 no-condition MoE"
        variant = "no_condition"
    else:
        family = "Other MoE"
        variant = "unknown"
    temp_match = re.search(r"_temp([^_]+)", name)
    cdrop_match = re.search(r"_cdrop([^_]+)", name)
    return {
        "family": family,
        "run_id": name.replace("_directions.csv", ""),
        "scale": scale_match.group(1) if scale_match else ("smoke" if name.startswith("p87_smoke") else "unknown"),
        "seed": seed_match.group(1) if seed_match else ("debug" if name.startswith("p87_smoke") else "unknown"),
        "variant": variant,
        "temperature": temp_match.group(1) if temp_match else "",
        "condition_dropout": cdrop_match.group(1) if cdrop_match else "0",
        "horizon_specific_gate": "1" if "_hgate1" in name else "0",
    }


@dataclass
class GroupStats:
    gate_count: int
    true_values: list[float] = field(default_factory=list)
    pred_values: list[float] = field(default_factory=list)
    gate_sums: list[float] = field(default_factory=list)
    entropy_sum: float = 0.0
    positive_true_count: int = 0
    positive_pred_count: int = 0

    def __post_init__(self) -> None:
        if not self.gate_sums:
            self.gate_sums = [0.0 for _ in range(self.gate_count)]

    def add(self, true_return: float, pred_score: float, gates: list[float]) -> None:
        self.true_values.append(true_return)
        self.pred_values.append(pred_score)
        self.positive_true_count += int(true_return > 0)
        self.positive_pred_count += int(pred_score > 0)
        self.entropy_sum += entropy(gates)
        for idx, weight in enumerate(gates):
            if idx >= len(self.gate_sums):
                self.gate_sums.append(0.0)
            self.gate_sums[idx] += weight

    def row(self, run: dict[str, str], horizon: str, condition_column: str, condition_value: str) -> dict[str, object]:
        row_count = len(self.true_values)
        gate_means = [value / row_count for value in self.gate_sums] if row_count else []
        sorted_means = sorted(gate_means, reverse=True)
        dominant_idx = max(range(len(gate_means)), key=gate_means.__getitem__) if gate_means else -1
        out: dict[str, object] = {
            **run,
            "horizon": horizon,
            "condition_column": condition_column,
            "condition_value": condition_value,
            "row_count": row_count,
            "pooled_spearman": spearman(self.pred_values, self.true_values),
            "mean_true_return": sum(self.true_values) / row_count if row_count else math.nan,
            "mean_pred_score": sum(self.pred_values) / row_count if row_count else math.nan,
            "positive_true_rate": self.positive_true_count / row_count if row_count else math.nan,
            "positive_pred_rate": self.positive_pred_count / row_count if row_count else math.nan,
            "mean_gate_entropy": self.entropy_sum / row_count if row_count else math.nan,
            "normalized_gate_entropy": (self.entropy_sum / row_count / math.log(len(gate_means))) if row_count and len(gate_means) > 1 else math.nan,
            "dominant_expert": f"expert_{dominant_idx}" if dominant_idx >= 0 else "none",
            "gate_spread": (sorted_means[0] - sorted_means[-1]) if sorted_means else math.nan,
            "top2_gate_gap": (sorted_means[0] - sorted_means[1]) if len(sorted_means) >= 2 else math.nan,
        }
        for idx, value in enumerate(gate_means):
            out[f"gate_expert_{idx}_mean"] = value
        return out


def collect_files(patterns: list[str]) -> list[Path]:
    files: list[Path] = []
    seen: set[Path] = set()
    for pattern in patterns:
        for path in sorted(METRICS_DIR.glob(pattern)):
            if path not in seen:
                seen.add(path)
                files.append(path)
    return files


def collect(patterns: list[str], condition_columns: list[str], split: str, min_rows: int) -> tuple[list[dict[str, object]], list[dict[str, object]], list[dict[str, object]]]:
    groups: dict[tuple[str, str, str, str], tuple[dict[str, str], GroupStats]] = {}
    overall: dict[tuple[str, str], tuple[dict[str, str], GroupStats]] = {}
    file_rows: list[dict[str, object]] = []
    for path in collect_files(patterns):
        run = parse_run(path)
        file_row: dict[str, object] = {**run, "path": str(path.relative_to(PROJECT_ROOT)), "rows_read": 0, "rows_used": 0}
        with path.open(newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            gates = gate_columns(reader.fieldnames)
            available_conditions = [column for column in condition_columns if reader.fieldnames and column in reader.fieldnames]
            file_row["gate_count"] = len(gates)
            file_row["condition_columns"] = ",".join(available_conditions)
            if not gates:
                file_rows.append(file_row)
                continue
            for row in reader:
                file_row["rows_read"] = int(file_row["rows_read"]) + 1
                if row.get("split") != split:
                    continue
                horizon = row.get("horizon", "")
                true_return = safe_float(row.get("true_return"))
                pred_score = safe_float(row.get("pred_score"))
                gate_values = [safe_float(row.get(column)) for column in gates]
                if true_return is None or pred_score is None or any(value is None for value in gate_values):
                    continue
                clean_gates = [float(value) for value in gate_values if value is not None]
                file_row["rows_used"] = int(file_row["rows_used"]) + 1
                overall_key = (run["run_id"], horizon)
                if overall_key not in overall:
                    overall[overall_key] = (run, GroupStats(gate_count=len(clean_gates)))
                overall[overall_key][1].add(true_return, pred_score, clean_gates)
                for condition_column in available_conditions:
                    condition_value = row.get(condition_column, "")
                    if not condition_value:
                        continue
                    group_key = (run["run_id"], horizon, condition_column, condition_value)
                    if group_key not in groups:
                        groups[group_key] = (run, GroupStats(gate_count=len(clean_gates)))
                    groups[group_key][1].add(true_return, pred_score, clean_gates)
        file_rows.append(file_row)

    summary_rows = [
        stats.row(run, horizon, condition_column, condition_value)
        for (_, horizon, condition_column, condition_value), (run, stats) in groups.items()
        if len(stats.true_values) >= min_rows
    ]
    summary_rows.sort(
        key=lambda row: (
            str(row["family"]),
            str(row["run_id"]),
            str(row["condition_column"]),
            int(float(row["horizon"])) if str(row["horizon"]).isdigit() else 9999,
            -int(row["row_count"]),
            str(row["condition_value"]),
        )
    )
    overall_rows = [
        stats.row(run, horizon, "ALL", "ALL")
        for (_, horizon), (run, stats) in overall.items()
        if len(stats.true_values) >= min_rows
    ]
    overall_rows.sort(
        key=lambda row: (
            str(row["family"]),
            str(row["run_id"]),
            int(float(row["horizon"])) if str(row["horizon"]).isdigit() else 9999,
        )
    )
    return summary_rows, overall_rows, file_rows


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames: list[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with path.open("w", newline="", encoding="utf-8") as handle:
        if not fieldnames:
            handle.write("")
            return
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def fmt(value: object, digits: int = 6) -> str:
    if isinstance(value, int):
        return str(value)
    if isinstance(value, str):
        return value
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return ""
    return "" if not math.isfinite(parsed) else f"{parsed:.{digits}f}"


def table(rows: list[dict[str, object]], columns: list[str], limit: int = 30) -> list[str]:
    if not rows:
        return ["_No rows._"]
    out = ["| " + " | ".join(columns) + " |", "| " + " | ".join(["---"] * len(columns)) + " |"]
    for row in rows[:limit]:
        out.append("| " + " | ".join(fmt(row.get(column, "")) for column in columns) + " |")
    return out


def rel(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(PROJECT_ROOT))
    except ValueError:
        return str(path)


def main() -> None:
    args = parse_args()
    output_prefix = Path(args.output_prefix)
    summary_rows, overall_rows, file_rows = collect(args.patterns, args.condition_columns, args.split, args.min_rows)
    summary_path = output_prefix.with_suffix(".csv")
    overall_path = output_prefix.with_name(output_prefix.name + "_overall.csv")
    files_path = output_prefix.with_name(output_prefix.name + "_files.csv")
    report_path = output_prefix.with_suffix(".md")
    write_csv(summary_path, summary_rows)
    write_csv(overall_path, overall_rows)
    write_csv(files_path, file_rows)

    specialization_rows = sorted(summary_rows, key=lambda row: float(row.get("gate_spread", 0.0)), reverse=True)
    low_entropy_rows = sorted(summary_rows, key=lambda row: float(row.get("normalized_gate_entropy", 9.0)))
    rankic_rows = sorted(
        [row for row in summary_rows if math.isfinite(float(row.get("pooled_spearman", math.nan)))],
        key=lambda row: float(row.get("pooled_spearman", 0.0)),
        reverse=True,
    )
    core_columns = [
        "family",
        "scale",
        "seed",
        "variant",
        "horizon",
        "condition_column",
        "condition_value",
        "row_count",
        "pooled_spearman",
        "normalized_gate_entropy",
        "dominant_expert",
        "gate_spread",
        "top2_gate_gap",
    ]
    lines = [
        "# Unified Transformer-MoE Gate Audit",
        "",
        "This report audits whether P84/P85/P86/P87 Transformer-MoE gates form interpretable soft expert mixtures across industry groups.",
        "",
        "Important: lower entropy or a dominant expert is useful only if predictive metrics remain strong. This audit explains routing; it is not a replacement for date-mean RankIC.",
        "",
        "## Files Read",
        "",
        *table(file_rows, ["family", "scale", "seed", "variant", "path", "rows_read", "rows_used", "gate_count", "condition_columns"], limit=50),
        "",
        "## Overall Gate Statistics",
        "",
        *table(overall_rows, ["family", "scale", "seed", "variant", "horizon", "row_count", "pooled_spearman", "normalized_gate_entropy", "dominant_expert", "gate_spread"], limit=50),
        "",
        "## Strongest Gate Specialization",
        "",
        *table(specialization_rows, core_columns, limit=40),
        "",
        "## Lowest Gate Entropy Groups",
        "",
        *table(low_entropy_rows, core_columns, limit=40),
        "",
        "## Strongest Pooled Within-Group Spearman",
        "",
        *table(rankic_rows, core_columns, limit=40),
        "",
        "## Output Files",
        "",
        f"- Summary CSV: `{rel(summary_path)}`",
        f"- Overall CSV: `{rel(overall_path)}`",
        f"- Files CSV: `{rel(files_path)}`",
    ]
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {report_path}")
    print(f"wrote {summary_path}")
    print(f"wrote {overall_path}")
    print(f"wrote {files_path}")


if __name__ == "__main__":
    main()
