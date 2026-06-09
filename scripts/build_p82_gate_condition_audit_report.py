from __future__ import annotations

import csv
import math
import re
from dataclasses import dataclass, field
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
METRICS_DIR = PROJECT_ROOT / "results" / "metrics"
REPORT_PATH = METRICS_DIR / "p82_gate_condition_audit_report.md"
SUMMARY_PATH = METRICS_DIR / "p82_gate_condition_audit_summary.csv"
SEPARATION_PATH = METRICS_DIR / "p82_gate_condition_audit_separation.csv"

MIN_CONDITION_ROWS = 50
REPORT_PREVIEW_ROWS = 60

DIRECTION_SPECS = [
    ("P84 local synthetic pipeline smoke", "p84_local_synthetic*_directions.csv"),
    ("P84 local real-data pipeline smoke", "p84_local_realdata*_directions.csv"),
    ("P81 PatchTST-MoE", "p81_patchtst_moe_*_directions.csv"),
    ("P83 P60-initialized PatchTST-MoE", "p83_patchtst_moe_from_p60_*_directions.csv"),
    ("P84 industry-aware P60-initialized PatchTST-MoE", "p84_industry_patchtst_moe_from_p60_*_directions.csv"),
    ("P82 multi-scale conditioned MoE", "p82_multiscale_conditioned_moe_*_directions.csv"),
    ("P82 multi-scale conditioned MoE", "p82_multiscale_patchtst_moe_*_directions.csv"),
]

CONDITION_COLUMNS = [
    "board_group",
    "industry_l1",
    "industry_l2",
    "industry_l3",
    "theme_group",
    "market_region",
    "volatility_regime",
    "liquidity_regime",
    "trend_regime",
]


@dataclass
class GateStats:
    gate_count: int
    row_count: int = 0
    true_sum: float = 0.0
    pred_sum: float = 0.0
    true_positive: int = 0
    pred_positive: int = 0
    entropy_sum: float = 0.0
    gate_sums: list[float] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not self.gate_sums:
            self.gate_sums = [0.0 for _ in range(self.gate_count)]

    def add(self, true_return: float, pred_score: float, gate_weights: list[float]) -> None:
        self.row_count += 1
        self.true_sum += true_return
        self.pred_sum += pred_score
        self.true_positive += int(true_return > 0)
        self.pred_positive += int(pred_score > 0)
        if gate_weights:
            entropy = -sum(weight * math.log(max(weight, 1e-12)) for weight in gate_weights)
            self.entropy_sum += entropy
            for idx, weight in enumerate(gate_weights):
                if idx >= len(self.gate_sums):
                    self.gate_sums.append(0.0)
                self.gate_sums[idx] += weight

    def as_row(
        self,
        family: str,
        run_id: str,
        scale: str,
        seed: str,
        split: str,
        horizon: str,
        condition_column: str,
        condition_value: str,
    ) -> dict[str, object]:
        gate_means = [value / self.row_count for value in self.gate_sums] if self.row_count else []
        dominant_idx = max(range(len(gate_means)), key=gate_means.__getitem__) if gate_means else None
        row: dict[str, object] = {
            "family": family,
            "run_id": run_id,
            "scale": scale,
            "seed": seed,
            "split": split,
            "horizon": horizon,
            "condition_column": condition_column,
            "condition_value": condition_value,
            "row_count": self.row_count,
            "mean_true_return": self.true_sum / self.row_count if self.row_count else math.nan,
            "mean_pred_score": self.pred_sum / self.row_count if self.row_count else math.nan,
            "positive_true_rate": self.true_positive / self.row_count if self.row_count else math.nan,
            "positive_pred_rate": self.pred_positive / self.row_count if self.row_count else math.nan,
            "mean_gate_entropy": self.entropy_sum / self.row_count if self.row_count else math.nan,
            "dominant_expert": f"expert_{dominant_idx}" if dominant_idx is not None else "none",
        }
        for idx, value in enumerate(gate_means):
            row[f"gate_expert_{idx}_mean"] = value
        return row


def direction_files() -> list[tuple[str, Path]]:
    seen: set[Path] = set()
    files: list[tuple[str, Path]] = []
    for family, pattern in DIRECTION_SPECS:
        for path in sorted(METRICS_DIR.glob(pattern)):
            if path in seen:
                continue
            seen.add(path)
            files.append((family, path))
    return files


def parse_scale_seed(path: Path) -> tuple[str, str]:
    name = path.name
    scale_match = re.search(r"_all_a_(\d+)_", name)
    seed_match = re.search(r"_seed(\d+)", name)
    return (
        scale_match.group(1) if scale_match else "unknown",
        seed_match.group(1) if seed_match else "unknown",
    )


def parse_float(value: str | None) -> float | None:
    if value is None or value == "":
        return None
    try:
        parsed = float(value)
    except ValueError:
        return None
    return parsed if math.isfinite(parsed) else None


def sorted_gate_columns(fieldnames: list[str] | None) -> list[str]:
    if not fieldnames:
        return []

    def gate_index(column: str) -> int:
        try:
            return int(column.rsplit("_", 1)[1])
        except ValueError:
            return 10_000

    return sorted([column for column in fieldnames if column.startswith("gate_expert_")], key=gate_index)


def add_stats(
    stats: dict[tuple[str, str, str, str, str, str, str, str], GateStats],
    key: tuple[str, str, str, str, str, str, str, str],
    gate_count: int,
    true_return: float,
    pred_score: float,
    gate_weights: list[float],
) -> None:
    if key not in stats:
        stats[key] = GateStats(gate_count=gate_count)
    stats[key].add(true_return=true_return, pred_score=pred_score, gate_weights=gate_weights)


def collect_stats(files: list[tuple[str, Path]]) -> tuple[list[dict[str, object]], list[str]]:
    stats: dict[tuple[str, str, str, str, str, str, str, str], GateStats] = {}
    discovered_gate_columns: set[str] = set()
    for family, path in files:
        scale, seed = parse_scale_seed(path)
        run_id = path.name.replace("_directions.csv", "")
        with path.open(newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            gate_columns = sorted_gate_columns(reader.fieldnames)
            discovered_gate_columns.update(gate_columns)
            if not gate_columns:
                continue
            for row in reader:
                split = row.get("split", "")
                if split != "test":
                    continue
                horizon = row.get("horizon", "")
                true_return = parse_float(row.get("true_return"))
                pred_score = parse_float(row.get("pred_score"))
                if true_return is None or pred_score is None:
                    continue
                gate_weights = [parse_float(row.get(column)) for column in gate_columns]
                if any(value is None for value in gate_weights):
                    continue
                clean_weights = [float(value) for value in gate_weights if value is not None]
                base_key = (family, run_id, scale, seed, split, horizon, "ALL", "ALL")
                add_stats(stats, base_key, len(clean_weights), true_return, pred_score, clean_weights)
                for column in CONDITION_COLUMNS:
                    value = row.get(column)
                    if value is None or value == "":
                        continue
                    key = (family, run_id, scale, seed, split, horizon, column, value)
                    add_stats(stats, key, len(clean_weights), true_return, pred_score, clean_weights)
    rows: list[dict[str, object]] = []
    for key, value in stats.items():
        family, run_id, scale, seed, split, horizon, condition_column, condition_value = key
        if condition_column != "ALL" and value.row_count < MIN_CONDITION_ROWS:
            continue
        rows.append(value.as_row(family, run_id, scale, seed, split, horizon, condition_column, condition_value))
    rows.sort(
        key=lambda row: (
            str(row["family"]),
            str(row["run_id"]),
            int(float(row["horizon"])) if str(row["horizon"]).replace(".", "", 1).isdigit() else 9999,
            str(row["condition_column"]),
            -int(row["row_count"]),
            str(row["condition_value"]),
        )
    )
    return rows, sorted(discovered_gate_columns)


def build_separation_rows(summary_rows: list[dict[str, object]]) -> list[dict[str, object]]:
    grouped: dict[tuple[str, str, str, str, str, str], list[dict[str, object]]] = {}
    for row in summary_rows:
        condition_column = str(row["condition_column"])
        if condition_column == "ALL":
            continue
        key = (
            str(row["family"]),
            str(row["run_id"]),
            str(row["scale"]),
            str(row["seed"]),
            str(row["horizon"]),
            condition_column,
        )
        grouped.setdefault(key, []).append(row)

    separation_rows: list[dict[str, object]] = []
    for key, rows in grouped.items():
        if len(rows) < 2:
            continue
        gate_columns = sorted(column for column in rows[0] if column.startswith("gate_expert_") and column.endswith("_mean"))
        for gate_column in gate_columns:
            parsed: list[tuple[str, float]] = []
            for row in rows:
                value = row.get(gate_column)
                if isinstance(value, float) and math.isfinite(value):
                    parsed.append((str(row["condition_value"]), value))
            if len(parsed) < 2:
                continue
            min_value, min_mean = min(parsed, key=lambda item: item[1])
            max_value, max_mean = max(parsed, key=lambda item: item[1])
            family, run_id, scale, seed, horizon, condition_column = key
            separation_rows.append(
                {
                    "family": family,
                    "run_id": run_id,
                    "scale": scale,
                    "seed": seed,
                    "horizon": horizon,
                    "condition_column": condition_column,
                    "expert": gate_column.replace("_mean", ""),
                    "min_condition": min_value,
                    "min_mean_gate": min_mean,
                    "max_condition": max_value,
                    "max_mean_gate": max_mean,
                    "spread": max_mean - min_mean,
                }
            )
    separation_rows.sort(key=lambda row: float(row["spread"]), reverse=True)
    return separation_rows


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
        if not math.isfinite(value):
            return "nan"
        return f"{value:.6f}"
    return str(value)


def markdown_table(rows: list[dict[str, object]], columns: list[str]) -> str:
    if not rows:
        return "pending"
    lines = ["| " + " | ".join(columns) + " |", "|" + "|".join(["---"] * len(columns)) + "|"]
    for row in rows:
        lines.append("| " + " | ".join(fmt(row.get(column, "")) for column in columns) + " |")
    return "\n".join(lines)


def write_report(files: list[tuple[str, Path]], summary_rows: list[dict[str, object]], separation_rows: list[dict[str, object]]) -> None:
    overall_rows = [row for row in summary_rows if row["condition_column"] == "ALL"]
    condition_rows = [row for row in summary_rows if row["condition_column"] != "ALL"]
    preview_condition_rows = sorted(condition_rows, key=lambda row: int(row["row_count"]), reverse=True)[:REPORT_PREVIEW_ROWS]
    preview_separation_rows = separation_rows[:REPORT_PREVIEW_ROWS]
    lines = [
        "# P82 Gate / Condition Audit Report",
        "",
        "This report audits whether Transformer-side MoE gates learn different expert mixtures across boards, themes and market regimes. It only uses `test` split rows from direction files.",
        "",
        "## Input Files",
        "",
        markdown_table(
            [{"family": family, "file": path.name} for family, path in files],
            ["family", "file"],
        )
        if files
        else "P81/P82 direction files are pending. Run the remote smoke/full jobs first.",
        "",
        "## Overall Gate Usage",
        "",
        markdown_table(
            overall_rows,
            ["family", "run_id", "scale", "seed", "horizon", "row_count", "mean_gate_entropy", "dominant_expert"],
        ),
        "",
        "## Condition Gate Usage Preview",
        "",
        markdown_table(
            preview_condition_rows,
            [
                "family",
                "run_id",
                "scale",
                "seed",
                "horizon",
                "condition_column",
                "condition_value",
                "row_count",
                "mean_gate_entropy",
                "dominant_expert",
                "positive_true_rate",
                "positive_pred_rate",
            ],
        ),
        "",
        "## Strongest Gate Separations",
        "",
        markdown_table(
            preview_separation_rows,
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
        "## How To Read",
        "",
        "- Healthy MoE: entropy is not near zero and different condition values prefer different experts.",
        "- Collapsed MoE: one expert dominates every condition and separation spreads are tiny.",
        "- Paper-positive result: P82 improves RankIC over P81/P60 and gate separation shows interpretable specialization.",
        "- Paper-mixed result: P82 does not improve RankIC but gate audit reveals which industry/regime split deserves a future dedicated expert.",
        "",
        f"CSV summary: `{SUMMARY_PATH.relative_to(PROJECT_ROOT)}`",
        f"CSV separation: `{SEPARATION_PATH.relative_to(PROJECT_ROOT)}`",
        "",
    ]
    REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    files = direction_files()
    summary_rows, _ = collect_stats(files)
    separation_rows = build_separation_rows(summary_rows)
    write_csv(SUMMARY_PATH, summary_rows)
    write_csv(SEPARATION_PATH, separation_rows)
    write_report(files, summary_rows, separation_rows)
    print(REPORT_PATH)


if __name__ == "__main__":
    main()
