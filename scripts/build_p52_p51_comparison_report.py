from __future__ import annotations

import csv
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
METRICS = ROOT / "results" / "metrics"


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def fmt(value: float) -> str:
    if pd.isna(value):
        return "NA"
    return f"{float(value):.6f}"


def p52_token_rows(prefix: str) -> list[dict[str, str]]:
    rows = read_csv(METRICS / f"{prefix}_summary.csv")
    out: list[dict[str, str]] = []
    for row in rows:
        if row.get("split") != "test":
            continue
        out.append(
            {
                "family": "P52 Kronos-style token LM",
                "model": prefix,
                "metric_scope": "next-token h1 probe",
                "horizon": "1",
                "rankic": row.get("h1_rankic_mean", "NA"),
                "dates": row.get("h1_rankic_date_count", ""),
                "extra": f"loss={row.get('loss', 'NA')}, ppl={row.get('perplexity', 'NA')}",
            }
        )
    return out


def p52_probe_rows(prefix: str) -> list[dict[str, str]]:
    rows = read_csv(METRICS / f"{prefix}_summary.csv")
    out: list[dict[str, str]] = []
    for row in rows:
        out.append(
            {
                "family": "P52 Kronos-style token LM",
                "model": prefix,
                "metric_scope": "autoregressive token probe",
                "horizon": row.get("horizon", ""),
                "rankic": row.get("mean_rankic", "NA"),
                "dates": row.get("date_count", ""),
                "extra": f"positive_rate={row.get('positive_rate', 'NA')}",
            }
        )
    return out


def p51_rows() -> list[dict[str, str]]:
    rows = read_csv(METRICS / "p51_date_intersection_audit.csv")
    out: list[dict[str, str]] = []
    for row in rows:
        if row.get("horizon") != "30":
            continue
        out.append(
            {
                "family": "P51 continuous Patch Transformer",
                "model": f"all-A {row.get('sample')}",
                "metric_scope": "same-date RankIC lift vs Ridge",
                "horizon": row.get("horizon", ""),
                "rankic": row.get("p51_intersection_mean", "NA"),
                "dates": row.get("intersection_dates", ""),
                "extra": f"ridge={row.get('ridge_intersection_mean', 'NA')}, lift={row.get('lift_intersection', 'NA')}",
            }
        )
    return out


def build() -> None:
    rows: list[dict[str, str]] = []
    rows.extend(p51_rows())
    rows.extend(p52_token_rows("p52_smoke_kronos_style_token_lm"))
    rows.extend(p52_token_rows("p52_all_a_300_kronos_style_token_lm_cuda"))
    rows.extend(p52_token_rows("p52_all_a_1000_kronos_style_token_lm_cuda"))
    rows.extend(p52_probe_rows("p52_all_a_300_kronos_style_token_lm_cuda_test_autoregressive_probe"))
    rows.extend(p52_probe_rows("p52_all_a_1000_kronos_style_token_lm_cuda_test_autoregressive_probe"))

    output_csv = METRICS / "p52_p51_comparison.csv"
    output_md = METRICS / "p52_p51_comparison_report.md"
    if rows:
        with output_csv.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

    lines = [
        "# P51 vs P52 Comparison",
        "",
        "P51 and P52 answer different questions: P51 is a continuous Patch Transformer optimized for return ranking; P52 is a Kronos-style K-line token language model.",
        "",
        "| family | model | scope | h | RankIC / score | dates | extra |",
        "|---|---|---|---:|---:|---:|---|",
    ]
    for row in rows:
        rankic = row.get("rankic", "NA")
        try:
            rankic = fmt(float(rankic))
        except ValueError:
            pass
        lines.append(
            "| {family} | {model} | {metric_scope} | {horizon} | "
            f"{rankic} | "
            "{dates} | {extra} |".format(**row)
        )
    lines.extend(
        [
            "",
            "Interpretation:",
            "- Do not compare P52 token loss directly with P51 RankIC.",
            "- P52's key evidence is whether autoregressive token probes produce stable cross-sectional RankIC after enough assets and dates.",
            "- P51 remains the stronger h30 ranking baseline until P52 probe or adapter results beat it under a same-date protocol.",
            "",
        ]
    )
    output_md.write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {output_csv}")
    print(f"wrote {output_md}")


if __name__ == "__main__":
    build()
