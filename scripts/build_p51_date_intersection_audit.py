from __future__ import annotations

import csv
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
METRICS = ROOT / "results" / "metrics"

PAIRS = [
    (
        300,
        "p51_all_a_300_patch_transformer_cuda_pilot_rankic_by_date.csv",
        "p51_compare_ridge_all_a_300_seed7_rankic_by_date.csv",
    ),
    (
        1000,
        "p51_all_a_1000_patch_transformer_cuda_pilot_rankic_by_date.csv",
        "p51_compare_ridge_all_a_1000_seed7_rankic_by_date.csv",
    ),
]


def fmt(value: float) -> str:
    if pd.isna(value):
        return "NA"
    return f"{float(value):.6f}"


def read_p51(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame(columns=["date", "horizon", "p51_rankic"])
    frame = pd.read_csv(path)
    if "split" in frame.columns:
        frame = frame[frame["split"] == "test"].copy()
    frame = frame.rename(columns={"origin_date": "date", "rankic": "p51_rankic"})
    frame["date"] = pd.to_datetime(frame["date"]).dt.strftime("%Y-%m-%d")
    frame["horizon"] = frame["horizon"].astype(int)
    frame["p51_rankic"] = pd.to_numeric(frame["p51_rankic"], errors="coerce")
    return frame[["date", "horizon", "p51_rankic"]].dropna()


def read_ridge(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame(columns=["date", "horizon", "ridge_rankic"])
    frame = pd.read_csv(path)
    if "score" in frame.columns:
        frame = frame[frame["score"] == "kline_ridge"].copy()
    frame = frame.rename(columns={"rankic": "ridge_rankic"})
    frame["date"] = pd.to_datetime(frame["date"]).dt.strftime("%Y-%m-%d")
    frame["horizon"] = frame["horizon"].astype(int)
    frame["ridge_rankic"] = pd.to_numeric(frame["ridge_rankic"], errors="coerce")
    return frame[["date", "horizon", "ridge_rankic"]].dropna()


def audit_pair(sample: int, p51_filename: str, ridge_filename: str) -> list[dict[str, str]]:
    p51 = read_p51(METRICS / p51_filename)
    ridge = read_ridge(METRICS / ridge_filename)
    horizons = sorted(set(p51["horizon"].unique()) | set(ridge["horizon"].unique()))
    rows: list[dict[str, str]] = []
    for horizon in horizons:
        p = p51[p51["horizon"] == horizon].copy()
        r = ridge[ridge["horizon"] == horizon].copy()
        merged = p.merge(r, on=["date", "horizon"], how="inner")
        p_dates = int(p["date"].nunique())
        r_dates = int(r["date"].nunique())
        inter_dates = int(merged["date"].nunique())
        p_all = float(p["p51_rankic"].mean()) if not p.empty else float("nan")
        r_all = float(r["ridge_rankic"].mean()) if not r.empty else float("nan")
        p_inter = float(merged["p51_rankic"].mean()) if not merged.empty else float("nan")
        r_inter = float(merged["ridge_rankic"].mean()) if not merged.empty else float("nan")
        daily_corr = (
            float(merged["p51_rankic"].corr(merged["ridge_rankic"]))
            if len(merged) >= 2 and merged["p51_rankic"].nunique() > 1 and merged["ridge_rankic"].nunique() > 1
            else float("nan")
        )
        rows.append(
            {
                "sample": str(sample),
                "horizon": str(int(horizon)),
                "p51_dates": str(p_dates),
                "ridge_dates": str(r_dates),
                "intersection_dates": str(inter_dates),
                "p51_all_mean": fmt(p_all),
                "ridge_all_mean": fmt(r_all),
                "lift_all_dates": fmt(p_all - r_all),
                "p51_intersection_mean": fmt(p_inter),
                "ridge_intersection_mean": fmt(r_inter),
                "lift_intersection": fmt(p_inter - r_inter),
                "p51_overlap_rate": fmt(inter_dates / p_dates if p_dates else float("nan")),
                "ridge_overlap_rate": fmt(inter_dates / r_dates if r_dates else float("nan")),
                "daily_rankic_corr": fmt(daily_corr),
                "status": "complete" if inter_dates > 0 else "missing",
            }
        )
    return rows


def build() -> None:
    rows: list[dict[str, str]] = []
    for sample, p51_filename, ridge_filename in PAIRS:
        rows.extend(audit_pair(sample, p51_filename, ridge_filename))

    output_csv = METRICS / "p51_date_intersection_audit.csv"
    output_md = METRICS / "p51_date_intersection_audit.md"
    if rows:
        with output_csv.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

    lines = [
        "# P51 Date Intersection Audit",
        "",
        "This audit compares P51 Patch Transformer and same-seed Ridge on identical test-date intersections.",
        "",
        "| sample | h | P51 dates | Ridge dates | intersection | P51 all | Ridge all | lift all | P51 intersect | Ridge intersect | lift intersect |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            "| {sample} | {horizon} | {p51_dates} | {ridge_dates} | {intersection_dates} | "
            "{p51_all_mean} | {ridge_all_mean} | {lift_all_dates} | "
            "{p51_intersection_mean} | {ridge_intersection_mean} | {lift_intersection} |".format(**row)
        )
    lines.extend(
        [
            "",
            "Interpretation:",
            "- `lift all` is the loose comparison from each model's own available dates.",
            "- `lift intersect` is the stricter comparison using only dates shared by both models.",
            "- If the two lifts diverge, the benchmark should report the intersection lift.",
            "",
        ]
    )
    complete = [row for row in rows if row["status"] == "complete"]
    if complete:
        positive = [row for row in complete if row["lift_intersection"] != "NA" and float(row["lift_intersection"]) > 0]
        lines.append(f"Complete horizon comparisons: {len(complete)}; positive intersection lifts: {len(positive)}.")
        lines.append("")
    output_md.write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {output_csv}")
    print(f"wrote {output_md}")


if __name__ == "__main__":
    build()
