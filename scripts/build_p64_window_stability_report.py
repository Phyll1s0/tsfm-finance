from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]


DEFAULT_LEADERBOARDS = [
    (
        "n8",
        PROJECT_ROOT / "results" / "metrics" / "p63_all_a_300_h12_same_window_leaderboard_final_summary.csv",
    ),
    (
        "n16",
        PROJECT_ROOT / "results" / "metrics" / "p64_all_a_300_h12_n16_same_window_leaderboard_summary.csv",
    ),
    (
        "n24",
        PROJECT_ROOT / "results" / "metrics" / "p64_all_a_300_h12_n24_same_window_leaderboard_summary.csv",
    ),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare P64 h12 leaderboard stability across window counts.")
    parser.add_argument(
        "--leaderboard",
        action="append",
        default=[],
        help="Optional label=path leaderboard summary. Defaults to n8/n16/n24 when files exist.",
    )
    parser.add_argument("--output-prefix", default="p64_h12_window_stability")
    return parser.parse_args()


def parse_labeled_path(spec: str) -> tuple[str, Path]:
    if "=" not in spec:
        path = Path(spec)
        return path.stem, path
    label, path = spec.split("=", 1)
    return label.strip(), Path(path)


def read_leaderboard(label: str, path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path)
    frame["window_label"] = label
    frame["source_path"] = str(path)
    frame["rank"] = frame["mean_rank_ic"].rank(method="first", ascending=False).astype(int)
    keep = [
        "window_label",
        "rank",
        "model",
        "window_count",
        "mean_rank_ic",
        "positive_rank_ic_rate",
        "rank_ic_ir",
        "mean_long_short_spread",
        "mean_directional_accuracy",
    ]
    return frame[keep].sort_values("rank")


def build_delta_table(combined: pd.DataFrame) -> pd.DataFrame:
    labels = list(dict.fromkeys(combined["window_label"].tolist()))
    rows: list[dict[str, object]] = []
    for model, group in combined.groupby("model", sort=False):
        row: dict[str, object] = {"model": model}
        for label in labels:
            item = group[group["window_label"] == label]
            if item.empty:
                row[f"{label}_rank"] = pd.NA
                row[f"{label}_rank_ic"] = pd.NA
                row[f"{label}_positive_rate"] = pd.NA
                continue
            first = item.iloc[0]
            row[f"{label}_rank"] = int(first["rank"])
            row[f"{label}_rank_ic"] = float(first["mean_rank_ic"])
            row[f"{label}_positive_rate"] = float(first["positive_rank_ic_rate"])
        if "n8" in labels and "n16" in labels:
            n8 = row.get("n8_rank_ic")
            n16 = row.get("n16_rank_ic")
            row["n16_minus_n8_rank_ic"] = (
                float(n16) - float(n8) if pd.notna(n8) and pd.notna(n16) else pd.NA
            )
            n8_rank = row.get("n8_rank")
            n16_rank = row.get("n16_rank")
            row["n16_rank_change_vs_n8"] = (
                int(n8_rank) - int(n16_rank) if pd.notna(n8_rank) and pd.notna(n16_rank) else pd.NA
            )
        if "n16" in labels and "n24" in labels:
            n16 = row.get("n16_rank_ic")
            n24 = row.get("n24_rank_ic")
            row["n24_minus_n16_rank_ic"] = (
                float(n24) - float(n16) if pd.notna(n16) and pd.notna(n24) else pd.NA
            )
            n16_rank = row.get("n16_rank")
            n24_rank = row.get("n24_rank")
            row["n24_rank_change_vs_n16"] = (
                int(n16_rank) - int(n24_rank) if pd.notna(n16_rank) and pd.notna(n24_rank) else pd.NA
            )
        rows.append(row)
    return pd.DataFrame(rows)


def fmt(value: object, digits: int = 6) -> str:
    if pd.isna(value):
        return "n/a"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def write_report(path: Path, combined: pd.DataFrame, delta: pd.DataFrame) -> None:
    labels = list(dict.fromkeys(combined["window_label"].tolist()))
    lines = [
        "# P64 h12 Window Stability Report",
        "",
        "This report compares the same all-A 300 h12 benchmark as the number of Kronos calendar windows grows.",
        "",
        "## Leaderboards",
        "",
    ]
    for label in labels:
        sub = combined[combined["window_label"] == label].sort_values("rank").head(12)
        lines.extend(
            [
                f"### {label}",
                "",
                "| rank | model | windows | mean RankIC | positive rate | RankIC IR | long-short |",
                "|---:|---|---:|---:|---:|---:|---:|",
            ]
        )
        for row in sub.to_dict("records"):
            lines.append(
                "| {rank} | {model} | {windows} | {rankic} | {pos} | {ir} | {spread} |".format(
                    rank=int(row["rank"]),
                    model=row["model"],
                    windows=int(row["window_count"]),
                    rankic=fmt(row["mean_rank_ic"]),
                    pos=f"{float(row['positive_rank_ic_rate']):.2%}" if pd.notna(row["positive_rank_ic_rate"]) else "n/a",
                    ir=fmt(row["rank_ic_ir"]),
                    spread=fmt(row["mean_long_short_spread"]),
                )
            )
        lines.append("")

    lines.extend(
        [
            "## Common-model Delta",
            "",
            "| model | n8 RankIC | n16 RankIC | n16-n8 | n8 rank | n16 rank | rank change |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    delta_sorted = delta.copy()
    if "n16_rank" in delta_sorted.columns:
        delta_sorted = delta_sorted.sort_values("n16_rank", na_position="last")
    for row in delta_sorted.to_dict("records"):
        lines.append(
            "| {model} | {n8} | {n16} | {diff} | {r8} | {r16} | {rchange} |".format(
                model=row["model"],
                n8=fmt(row.get("n8_rank_ic")),
                n16=fmt(row.get("n16_rank_ic")),
                diff=fmt(row.get("n16_minus_n8_rank_ic")),
                r8=fmt(row.get("n8_rank"), digits=0),
                r16=fmt(row.get("n16_rank"), digits=0),
                rchange=fmt(row.get("n16_rank_change_vs_n8"), digits=0),
            )
        )

    if "n24_rank_ic" in delta.columns:
        lines.extend(
            [
                "",
                "## n24 Extension",
                "",
                "| model | n16 RankIC | n24 RankIC | n24-n16 | n16 rank | n24 rank | rank change |",
                "|---|---:|---:|---:|---:|---:|---:|",
            ]
        )
        delta_n24 = delta.copy()
        if "n24_rank" in delta_n24.columns:
            delta_n24 = delta_n24.sort_values("n24_rank", na_position="last")
        for row in delta_n24.to_dict("records"):
            lines.append(
                "| {model} | {n16} | {n24} | {diff} | {r16} | {r24} | {rchange} |".format(
                    model=row["model"],
                    n16=fmt(row.get("n16_rank_ic")),
                    n24=fmt(row.get("n24_rank_ic")),
                    diff=fmt(row.get("n24_minus_n16_rank_ic")),
                    r16=fmt(row.get("n16_rank"), digits=0),
                    r24=fmt(row.get("n24_rank"), digits=0),
                    rchange=fmt(row.get("n24_rank_change_vs_n16"), digits=0),
                )
            )

    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    specs = [parse_labeled_path(spec) for spec in args.leaderboard]
    if not specs:
        specs = [(label, path) for label, path in DEFAULT_LEADERBOARDS if path.exists()]
    if not specs:
        raise RuntimeError("No leaderboard summary files found.")

    frames = [read_leaderboard(label, path) for label, path in specs if path.exists()]
    combined = pd.concat(frames, ignore_index=True)
    delta = build_delta_table(combined)

    metrics_dir = PROJECT_ROOT / "results" / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    combined_path = metrics_dir / f"{args.output_prefix}_leaderboards.csv"
    delta_path = metrics_dir / f"{args.output_prefix}_delta.csv"
    report_path = metrics_dir / f"{args.output_prefix}_report.md"
    combined.to_csv(combined_path, index=False)
    delta.to_csv(delta_path, index=False)
    write_report(report_path, combined, delta)
    print(f"wrote {combined_path}")
    print(f"wrote {delta_path}")
    print(f"wrote {report_path}")


if __name__ == "__main__":
    main()
