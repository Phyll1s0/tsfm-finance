from __future__ import annotations

import argparse
import csv
from collections import Counter
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
FEATURE_REQUIRED = [
    "symbol",
    "date",
    "split",
    "target_return_5",
    "target_return_20",
    "target_return_30",
    "target_direction_5",
    "target_direction_20",
    "target_direction_30",
    "target_realized_vol_5",
    "target_realized_vol_20",
    "target_realized_vol_30",
]
P60_CHECKPOINT_PATTERNS = [
    "results/models/p60_patchtst_date_rank_finetune_from_random_all_a_300_h5_h20_h30_ctx60_p15s15_dm16_l1_rw0003_lr2e4_seed{seed}.pt",
    "results/models/p60_patchtst_asym_short_finetune_from_daterank_all_a_300_h5_h20_h30_ctx60_p15s15_dm16_l1_rw0003_tail2_q20_lr1e4_seed{seed}.pt",
    "results/models/p60_patchtst_tiny_smoke_all_a_300_epoch1.pt",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Preflight checks for P84 industry-aware Transformer-MoE.")
    parser.add_argument("--feature-dir", default=str(PROJECT_ROOT / "data" / "processed"))
    parser.add_argument("--scales", type=int, nargs="+", default=[300, 1000])
    parser.add_argument("--seeds", type=int, nargs="+", default=[7])
    parser.add_argument("--industry-labels", default=str(PROJECT_ROOT / "configs" / "a_share_industry_labels.csv"))
    parser.add_argument("--condition-labels", default=str(PROJECT_ROOT / "configs" / "p84_condition_labels.csv"))
    parser.add_argument("--min-industry-coverage", type=float, default=0.7)
    parser.add_argument("--output", default=str(PROJECT_ROOT / "results" / "metrics" / "p84_preflight_report.md"))
    parser.add_argument("--csv-output", default=str(PROJECT_ROOT / "results" / "metrics" / "p84_preflight_checks.csv"))
    return parser.parse_args()


def read_header(path: Path) -> list[str]:
    with path.open(newline="", encoding="utf-8") as handle:
        return next(csv.reader(handle))


def count_lines(path: Path) -> int:
    with path.open("rb") as handle:
        return max(sum(1 for _ in handle) - 1, 0)


def add_check(rows: list[dict[str, str]], name: str, status: str, detail: str) -> None:
    rows.append({"check": name, "status": status, "detail": detail})


def check_features(feature_dir: Path, scales: list[int], rows: list[dict[str, str]]) -> None:
    for scale in scales:
        path = feature_dir / f"p51_all_a_{scale}_features_h5_h20_h30.csv"
        if not path.exists():
            add_check(rows, f"features_scale_{scale}", "FAIL", f"missing {path}")
            continue
        header = read_header(path)
        missing = [column for column in FEATURE_REQUIRED if column not in header]
        if missing:
            add_check(rows, f"features_scale_{scale}", "FAIL", f"missing columns: {missing}")
        else:
            add_check(rows, f"features_scale_{scale}", "PASS", f"{path} rows={count_lines(path)} columns={len(header)}")


def check_checkpoints(seeds: list[int], rows: list[dict[str, str]]) -> None:
    for seed in seeds:
        matches = [Path(pattern.format(seed=seed)) for pattern in P60_CHECKPOINT_PATTERNS]
        found = next((path for path in matches if path.exists()), None)
        if found is None:
            add_check(rows, f"p60_checkpoint_seed_{seed}", "FAIL", "missing P60 checkpoint candidates")
        else:
            add_check(rows, f"p60_checkpoint_seed_{seed}", "PASS", str(found))


def check_industry_labels(path: Path, min_coverage: float, rows: list[dict[str, str]]) -> None:
    if not path.exists():
        add_check(rows, "industry_labels", "FAIL", f"missing {path}; run scripts/build_p84_industry_labels.py")
        return
    with path.open(newline="", encoding="utf-8") as handle:
        label_rows = list(csv.DictReader(handle))
    required = {"symbol", "industry_l1", "industry_l2"}
    missing = sorted(required - set(label_rows[0].keys())) if label_rows else sorted(required)
    if missing:
        add_check(rows, "industry_labels_schema", "FAIL", f"missing columns: {missing}")
        return
    known = [row for row in label_rows if row.get("industry_l1") not in {"", "unknown_industry"}]
    coverage = len(known) / len(label_rows) if label_rows else 0.0
    source_counts = Counter(row.get("industry_source", "unknown") for row in label_rows)
    industry_counts = Counter(row.get("industry_l1", "unknown_industry") for row in label_rows)
    status = "PASS" if coverage >= min_coverage else "WARN"
    detail = (
        f"rows={len(label_rows)} coverage={coverage:.3f} "
        f"sources={dict(source_counts.most_common(5))} top_industries={dict(industry_counts.most_common(8))}"
    )
    add_check(rows, "industry_labels_coverage", status, detail)


def check_condition_labels(path: Path, rows: list[dict[str, str]]) -> None:
    if not path.exists():
        add_check(rows, "condition_labels", "FAIL", f"missing {path}; run scripts/build_p84_condition_labels.py")
        return
    with path.open(newline="", encoding="utf-8") as handle:
        label_rows = list(csv.DictReader(handle))
    required = {"symbol", "industry_l1", "industry_l2", "industry_l3", "industry_source"}
    missing = sorted(required - set(label_rows[0].keys())) if label_rows else sorted(required)
    if missing:
        add_check(rows, "condition_labels_schema", "FAIL", f"missing columns: {missing}")
        return
    source_counts = Counter(row.get("industry_source", "unknown") for row in label_rows)
    known_l1 = [row for row in label_rows if row.get("industry_l1") not in {"", "unknown_industry"}]
    known_l2 = [row for row in label_rows if row.get("industry_l2") not in {"", "unknown_industry"}]
    coverage_l1 = len(known_l1) / len(label_rows) if label_rows else 0.0
    coverage_l2 = len(known_l2) / len(label_rows) if label_rows else 0.0
    status = "PASS" if coverage_l1 >= 0.95 and coverage_l2 >= 0.95 else "WARN"
    detail = (
        f"rows={len(label_rows)} coverage_l1={coverage_l1:.3f} coverage_l2={coverage_l2:.3f} "
        f"sources={dict(source_counts.most_common(8))}"
    )
    add_check(rows, "condition_labels_coverage", status, detail)


def check_existing_outputs(rows: list[dict[str, str]]) -> None:
    metrics = sorted((PROJECT_ROOT / "results" / "metrics").glob("p84_industry_patchtst_moe_from_p60_*_rankic_summary.csv"))
    directions = sorted((PROJECT_ROOT / "results" / "metrics").glob("p84_industry_patchtst_moe_from_p60_*_directions.csv"))
    if metrics:
        add_check(rows, "p84_existing_rankic", "INFO", f"{len(metrics)} summary files, latest={metrics[-1]}")
    else:
        add_check(rows, "p84_existing_rankic", "INFO", "no P84 RankIC outputs yet")
    if directions:
        add_check(rows, "p84_existing_directions", "INFO", f"{len(directions)} direction files, latest={directions[-1]}")
    else:
        add_check(rows, "p84_existing_directions", "INFO", "no P84 direction outputs yet")


def write_csv(path: Path, rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["check", "status", "detail"])
        writer.writeheader()
        writer.writerows(rows)


def markdown_table(rows: list[dict[str, str]]) -> str:
    lines = ["| check | status | detail |", "|---|---|---|"]
    for row in rows:
        lines.append(f"| {row['check']} | {row['status']} | {row['detail']} |")
    return "\n".join(lines)


def write_report(path: Path, rows: list[dict[str, str]]) -> None:
    fail_count = sum(row["status"] == "FAIL" for row in rows)
    warn_count = sum(row["status"] == "WARN" for row in rows)
    status = "PASS" if fail_count == 0 else "FAIL"
    lines = [
        "# P84 Preflight Report",
        "",
        f"Overall: {status} / fails={fail_count} / warnings={warn_count}",
        "",
        markdown_table(rows),
        "",
        "## Next Command",
        "",
        "```bash",
        'SCALES="300 1000" SEEDS="7" EPOCHS=2 bash scripts/launch_p84_industry_transformer_moe_detached.sh',
        "bash scripts/status_p84_industry_transformer_moe.sh",
        "```",
        "",
        "A PASS preflight does not mean P84 has trained; it only means the remote machine is ready to start P84 smoke.",
        "",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    rows: list[dict[str, str]] = []
    check_features(Path(args.feature_dir), args.scales, rows)
    check_checkpoints(args.seeds, rows)
    check_industry_labels(Path(args.industry_labels), args.min_industry_coverage, rows)
    check_condition_labels(Path(args.condition_labels), rows)
    check_existing_outputs(rows)
    write_csv(Path(args.csv_output), rows)
    write_report(Path(args.output), rows)
    print(args.output)


if __name__ == "__main__":
    main()
