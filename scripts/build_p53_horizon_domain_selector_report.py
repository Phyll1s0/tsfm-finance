from __future__ import annotations

import argparse
import csv
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
HORIZONS = [1, 5, 20, 30]
SCORE_WEIGHTS = {1: 0.25, 5: 0.50, 20: 2.00, 30: 2.50}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="P53.13.4 horizon-specific domain selector audit.")
    parser.add_argument("--metrics-dir", default=str(PROJECT_ROOT / "results" / "metrics"))
    parser.add_argument("--original-prefix", default="p53_all_a_1000_cached_horizon_adapter_cuda")
    parser.add_argument("--adapted-prefix", default="p53_all_a_1000_adapted_cached_horizon_adapter_cuda")
    parser.add_argument("--output-prefix", default="p53_1000_horizon_domain_selector")
    return parser.parse_args()


def read_summary(path: Path) -> dict[str, dict[str, float]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        out: dict[str, dict[str, float]] = {}
        for row in reader:
            split = row["split"]
            out[split] = {}
            for key, value in row.items():
                if key == "split":
                    continue
                try:
                    out[split][key] = float(value)
                except (TypeError, ValueError):
                    pass
        return out


def weighted(values: dict[int, float]) -> float:
    total_weight = sum(SCORE_WEIGHTS[horizon] for horizon in values)
    return sum(values[horizon] * SCORE_WEIGHTS[horizon] for horizon in values) / total_weight


def choose_by_split(
    original: dict[str, dict[str, float]],
    adapted: dict[str, dict[str, float]],
    selector_split: str,
) -> tuple[dict[int, str], dict[int, float], dict[int, float]]:
    choices: dict[int, str] = {}
    selector_values: dict[int, float] = {}
    test_values: dict[int, float] = {}
    for horizon in HORIZONS:
        key = f"h{horizon}_rankic_mean"
        original_selector = original[selector_split][key]
        adapted_selector = adapted[selector_split][key]
        if adapted_selector > original_selector:
            choices[horizon] = "adapted"
            selector_values[horizon] = adapted_selector
            test_values[horizon] = adapted["test"][key]
        else:
            choices[horizon] = "original"
            selector_values[horizon] = original_selector
            test_values[horizon] = original["test"][key]
    return choices, selector_values, test_values


def write_report(path: Path, original: dict[str, dict[str, float]], adapted: dict[str, dict[str, float]]) -> None:
    original_test = {horizon: original["test"][f"h{horizon}_rankic_mean"] for horizon in HORIZONS}
    adapted_test = {horizon: adapted["test"][f"h{horizon}_rankic_mean"] for horizon in HORIZONS}
    val_choices, _, val_selected_test = choose_by_split(original, adapted, "val")
    oracle_choices, _, oracle_test = choose_by_split(original, adapted, "test")

    lines = [
        "# P53.13.4 Horizon-Specific Domain Selector Audit",
        "",
        "This audit compares original 1000-pool tokens against 1000-pool adapted tokens. It separates a valid validation-selected selector from a test-oracle upper bound.",
        "",
        "| branch | h1 | h5 | h20 | h30 | weighted |",
        "|---|---:|---:|---:|---:|---:|",
        "| original 1000 adapter | {h1:.6f} | {h5:.6f} | {h20:.6f} | {h30:.6f} | {weighted:.6f} |".format(
            h1=original_test[1],
            h5=original_test[5],
            h20=original_test[20],
            h30=original_test[30],
            weighted=weighted(original_test),
        ),
        "| adapted 1000 adapter | {h1:.6f} | {h5:.6f} | {h20:.6f} | {h30:.6f} | {weighted:.6f} |".format(
            h1=adapted_test[1],
            h5=adapted_test[5],
            h20=adapted_test[20],
            h30=adapted_test[30],
            weighted=weighted(adapted_test),
        ),
        "| validation-selected selector | {h1:.6f} | {h5:.6f} | {h20:.6f} | {h30:.6f} | {weighted:.6f} |".format(
            h1=val_selected_test[1],
            h5=val_selected_test[5],
            h20=val_selected_test[20],
            h30=val_selected_test[30],
            weighted=weighted(val_selected_test),
        ),
        "| test-oracle selector | {h1:.6f} | {h5:.6f} | {h20:.6f} | {h30:.6f} | {weighted:.6f} |".format(
            h1=oracle_test[1],
            h5=oracle_test[5],
            h20=oracle_test[20],
            h30=oracle_test[30],
            weighted=weighted(oracle_test),
        ),
        "",
        "## Selector Choices",
        "",
        "| horizon | validation-selected | test-oracle |",
        "|---:|---|---|",
    ]
    for horizon in HORIZONS:
        lines.append(f"| h{horizon} | {val_choices[horizon]} | {oracle_choices[horizon]} |")
    lines.extend(
        [
            "",
            "Interpretation:",
            "- Validation selects adapted tokens for all horizons because adapted validation RankIC is higher everywhere.",
            "- Test shows adapted tokens improve h30 and weighted score, but hurt h5.",
            "- The test-oracle selector is not deployable; it only shows the upper bound available if horizon selection were solved.",
            "- Next step should use rolling/frozen validation or horizon-specific calibration instead of choosing by test.",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    metrics_dir = Path(args.metrics_dir)
    original = read_summary(metrics_dir / f"{args.original_prefix}_summary.csv")
    adapted = read_summary(metrics_dir / f"{args.adapted_prefix}_summary.csv")
    output_path = metrics_dir / f"{args.output_prefix}_report.md"
    write_report(output_path, original, adapted)
    print(f"wrote {output_path}")


if __name__ == "__main__":
    main()
