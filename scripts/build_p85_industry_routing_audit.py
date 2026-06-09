from __future__ import annotations

import argparse
import csv
import math
import re
from dataclasses import dataclass, field
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
METRICS_DIR = PROJECT_ROOT / "results" / "metrics"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="P85 audit: summarize industry-level Transformer-MoE routing and within-industry RankIC."
    )
    parser.add_argument(
        "--patterns",
        nargs="+",
        default=[
            "p85_patchtst_moe_gate_tune_all_a_*_directions.csv",
            "p84_industry_patchtst_moe_from_p60_all_a_*_directions.csv",
        ],
    )
    parser.add_argument("--condition-column", default="industry_l1")
    parser.add_argument("--min-rows", type=int, default=200)
    parser.add_argument(
        "--output-prefix",
        default=str(METRICS_DIR / "p85_industry_routing_audit"),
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
    variant_match = re.search(r"_e\d+_(.+?)_temp", name)
    temp_match = re.search(r"_temp([^_]+)", name)
    balance_match = re.search(r"_bal([^_]+)", name)
    cdrop_match = re.search(r"_cdrop([^_]+)", name)
    family = "P85 condition/gate tuned MoE" if name.startswith("p85_") else "P84 industry-aware MoE"
    return {
        "family": family,
        "run_id": name.replace("_directions.csv", ""),
        "scale": scale_match.group(1) if scale_match else "unknown",
        "seed": seed_match.group(1) if seed_match else "unknown",
        "variant": variant_match.group(1) if variant_match else "baseline_or_unknown",
        "temperature": temp_match.group(1) if temp_match else "",
        "balance_weight": balance_match.group(1) if balance_match else "",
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

    def __post_init__(self) -> None:
        if not self.gate_sums:
            self.gate_sums = [0.0 for _ in range(self.gate_count)]

    def add(self, true_return: float, pred_score: float, gates: list[float]) -> None:
        self.true_values.append(true_return)
        self.pred_values.append(pred_score)
        self.entropy_sum += entropy(gates)
        for idx, weight in enumerate(gates):
            if idx >= len(self.gate_sums):
                self.gate_sums.append(0.0)
            self.gate_sums[idx] += weight

    def row(self, run: dict[str, str], horizon: str, condition_column: str, condition_value: str) -> dict[str, object]:
        row_count = len(self.true_values)
        gate_means = [value / row_count for value in self.gate_sums] if row_count else []
        dominant_idx = max(range(len(gate_means)), key=gate_means.__getitem__) if gate_means else -1
        sorted_means = sorted(gate_means, reverse=True)
        gate_spread = (sorted_means[0] - sorted_means[-1]) if sorted_means else math.nan
        top2_gap = (sorted_means[0] - sorted_means[1]) if len(sorted_means) >= 2 else math.nan
        out: dict[str, object] = {
            **run,
            "horizon": horizon,
            "condition_column": condition_column,
            "condition_value": condition_value,
            "row_count": row_count,
            "pooled_spearman": spearman(self.pred_values, self.true_values),
            "mean_true_return": sum(self.true_values) / row_count if row_count else math.nan,
            "mean_pred_score": sum(self.pred_values) / row_count if row_count else math.nan,
            "positive_true_rate": sum(value > 0 for value in self.true_values) / row_count if row_count else math.nan,
            "positive_pred_rate": sum(value > 0 for value in self.pred_values) / row_count if row_count else math.nan,
            "mean_gate_entropy": self.entropy_sum / row_count if row_count else math.nan,
            "dominant_expert": f"expert_{dominant_idx}" if dominant_idx >= 0 else "none",
            "gate_spread": gate_spread,
            "top2_gate_gap": top2_gap,
        }
        for idx, value in enumerate(gate_means):
            out[f"gate_expert_{idx}_mean"] = value
        return out


def collect(patterns: list[str], condition_column: str, min_rows: int) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    files: list[Path] = []
    seen: set[Path] = set()
    for pattern in patterns:
        for path in sorted(METRICS_DIR.glob(pattern)):
            if path not in seen:
                files.append(path)
                seen.add(path)

    groups: dict[tuple[str, str, str, str], tuple[dict[str, str], GroupStats]] = {}
    overall: dict[tuple[str, str, str], tuple[dict[str, str], GroupStats]] = {}
    for path in files:
        run = parse_run(path)
        with path.open(newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            gates = gate_columns(reader.fieldnames)
            if not gates or not reader.fieldnames or condition_column not in reader.fieldnames:
                continue
            for row in reader:
                if row.get("split") != "test":
                    continue
                horizon = row.get("horizon", "")
                condition_value = row.get(condition_column, "")
                true_return = safe_float(row.get("true_return"))
                pred_score = safe_float(row.get("pred_score"))
                gate_values = [safe_float(row.get(column)) for column in gates]
                if not condition_value or true_return is None or pred_score is None or any(value is None for value in gate_values):
                    continue
                clean_gates = [float(value) for value in gate_values if value is not None]
                run_key = run["run_id"]
                group_key = (run_key, horizon, condition_column, condition_value)
                if group_key not in groups:
                    groups[group_key] = (run, GroupStats(gate_count=len(clean_gates)))
                groups[group_key][1].add(true_return, pred_score, clean_gates)

                overall_key = (run_key, horizon, "ALL")
                if overall_key not in overall:
                    overall[overall_key] = (run, GroupStats(gate_count=len(clean_gates)))
                overall[overall_key][1].add(true_return, pred_score, clean_gates)

    summary_rows: list[dict[str, object]] = []
    for (_, horizon, column, value), (run, stats) in groups.items():
        if len(stats.true_values) < min_rows:
            continue
        summary_rows.append(stats.row(run, horizon, column, value))
    summary_rows.sort(
        key=lambda row: (
            str(row["family"]),
            str(row["run_id"]),
            int(float(row["horizon"])) if str(row["horizon"]).isdigit() else 9999,
            -int(row["row_count"]),
            str(row["condition_value"]),
        )
    )

    overall_rows = [
        stats.row(run, horizon, "ALL", condition_value)
        for (_, horizon, condition_value), (run, stats) in overall.items()
    ]
    overall_rows.sort(
        key=lambda row: (
            str(row["family"]),
            str(row["run_id"]),
            int(float(row["horizon"])) if str(row["horizon"]).isdigit() else 9999,
        )
    )
    return summary_rows, overall_rows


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


def fmt(value: object, digits: int = 6) -> str:
    if isinstance(value, (int, str)):
        return str(value)
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return ""
    return "" if not math.isfinite(parsed) else f"{parsed:.{digits}f}"


def table(rows: list[dict[str, object]], columns: list[str], limit: int = 20) -> list[str]:
    if not rows:
        return ["_No rows._"]
    out = ["| " + " | ".join(columns) + " |", "| " + " | ".join(["---"] * len(columns)) + " |"]
    for row in rows[:limit]:
        out.append("| " + " | ".join(fmt(row.get(column, "")) for column in columns) + " |")
    return out


def write_report(path: Path, summary_rows: list[dict[str, object]], overall_rows: list[dict[str, object]]) -> None:
    latest_rows = [
        row
        for row in summary_rows
        if row.get("family") == "P85 condition/gate tuned MoE"
        and row.get("variant") == "l1"
        and row.get("temperature") in {"0p7", "0.7"}
        and row.get("condition_dropout") == "0"
        and row.get("horizon_specific_gate") == "0"
    ]
    spread_rows = sorted(latest_rows, key=lambda row: float(row.get("gate_spread", 0.0)), reverse=True)
    rankic_rows = sorted(
        [row for row in latest_rows if math.isfinite(float(row.get("pooled_spearman", math.nan)))],
        key=lambda row: float(row.get("pooled_spearman", 0.0)),
        reverse=True,
    )
    lines = [
        "# P85 Industry Routing Audit",
        "",
        "This report audits whether the Transformer-MoE gate learns different soft expert mixtures across `industry_l1` groups on the test split.",
        "",
        "Important interpretation: a high-entropy soft gate is not a hard industry expert. The `pooled_spearman` column is an industry-level explanatory statistic over pooled test rows, not the official date-mean RankIC benchmark.",
        "",
        "## Overall Runs",
        "",
        *table(
            overall_rows,
            [
                "family",
                "scale",
                "seed",
                "variant",
                "temperature",
                "condition_dropout",
                "horizon_specific_gate",
                "horizon",
                "row_count",
                "pooled_spearman",
                "mean_gate_entropy",
                "dominant_expert",
                "gate_spread",
            ],
            limit=30,
        ),
        "",
        "## Largest Industry Gate Spread",
        "",
        *table(
            spread_rows,
            [
                "seed",
                "horizon",
                "condition_value",
                "row_count",
                "pooled_spearman",
                "dominant_expert",
                "gate_spread",
                "top2_gate_gap",
                "mean_gate_entropy",
            ],
            limit=30,
        ),
        "",
        "## Strongest Within-Industry RankIC",
        "",
        *table(
            rankic_rows,
            [
                "seed",
                "horizon",
                "condition_value",
                "row_count",
                "pooled_spearman",
                "dominant_expert",
                "gate_spread",
                "mean_true_return",
                "mean_pred_score",
            ],
            limit=30,
        ),
        "",
        "## Files",
        "",
        f"- Summary CSV: `{path.with_suffix('.csv').name}`",
        f"- Overall CSV: `{path.with_name(path.stem + '_overall.csv').name}`",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    output_prefix = Path(args.output_prefix)
    summary_rows, overall_rows = collect(args.patterns, args.condition_column, args.min_rows)
    summary_path = output_prefix.with_suffix(".csv")
    overall_path = output_prefix.with_name(output_prefix.name + "_overall.csv")
    report_path = output_prefix.with_suffix(".md")
    write_csv(summary_path, summary_rows)
    write_csv(overall_path, overall_rows)
    write_report(report_path, summary_rows, overall_rows)
    print(f"wrote {summary_path}")
    print(f"wrote {overall_path}")
    print(f"wrote {report_path}")


if __name__ == "__main__":
    main()
