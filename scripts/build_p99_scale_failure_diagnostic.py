from __future__ import annotations

import argparse
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
METRICS_DIR = PROJECT_ROOT / "results" / "metrics"
DEFAULT_FEATURES = PROJECT_ROOT / "data" / "processed" / "p51_all_a_1000_features_h5_h20_h30.csv"
DEFAULT_PATTERN = (
    "p87_industry_prior_moe_all_a_1000_h5_h20_h30_ctx60_p15s15_dm16_l1_e6_"
    "*p95b_scale1000*seed*_directions.csv"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "P99 diagnostic: explain P95b scale=1000 transfer failure by industry, "
            "liquidity, long-tail universe bucket, and MoE gate behavior."
        )
    )
    parser.add_argument("--metrics-dir", type=Path, default=METRICS_DIR)
    parser.add_argument("--directions", type=Path, nargs="*", default=None)
    parser.add_argument("--pattern", default=DEFAULT_PATTERN)
    parser.add_argument("--features", type=Path, default=DEFAULT_FEATURES)
    parser.add_argument("--split", default="test")
    parser.add_argument("--liquidity-split", default="train")
    parser.add_argument("--min-assets", type=int, default=20)
    parser.add_argument("--min-dates", type=int, default=30)
    parser.add_argument("--build-ensemble", action="store_true", default=True)
    parser.add_argument("--no-ensemble", action="store_false", dest="build_ensemble")
    parser.add_argument("--output-prefix", default=str(METRICS_DIR / "p99_p95b_scale1000_failure_diagnostic"))
    return parser.parse_args()


def fmt(value: object, digits: int = 6) -> str:
    if value is None:
        return ""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return str(value)
    if not math.isfinite(number):
        return ""
    return f"{number:.{digits}g}"


def markdown_table(frame: pd.DataFrame, columns: list[str], max_rows: int | None = None) -> str:
    if frame.empty:
        return "(empty)"
    use_cols = [col for col in columns if col in frame.columns]
    view = frame[use_cols].head(max_rows).copy() if max_rows else frame[use_cols].copy()
    lines = ["|" + "|".join(use_cols) + "|", "|" + "|".join(["---"] * len(use_cols)) + "|"]
    for _, row in view.iterrows():
        lines.append("|" + "|".join(fmt(row[col]) for col in use_cols) + "|")
    return "\n".join(lines)


def collect_direction_files(args: argparse.Namespace) -> list[Path]:
    if args.directions:
        return [Path(path) for path in args.directions]
    return sorted(Path(args.metrics_dir).glob(args.pattern))


def parse_seed(path: Path) -> str:
    match = re.search(r"_seed(\d+)", path.name)
    return match.group(1) if match else "unknown"


def load_liquidity(features_path: Path, split: str) -> pd.DataFrame:
    if not features_path.exists():
        return pd.DataFrame(
            columns=[
                "symbol",
                "avg_amount",
                "median_amount",
                "avg_volume",
                "avg_turn",
                "liquidity_rank",
                "universe_bucket",
                "liquidity_bucket",
            ]
        )

    header = pd.read_csv(features_path, nrows=0)
    usecols = [col for col in ["symbol", "amount", "volume", "turn", "split"] if col in header.columns]
    data = pd.read_csv(features_path, usecols=usecols)
    data["symbol"] = data["symbol"].astype(str)
    if "split" in data.columns and split:
        filtered = data[data["split"].astype(str).eq(split)].copy()
        if not filtered.empty:
            data = filtered
    for col in ["amount", "volume", "turn"]:
        if col in data.columns:
            data[col] = pd.to_numeric(data[col], errors="coerce")
    grouped = data.groupby("symbol", as_index=False).agg(
        avg_amount=("amount", "mean") if "amount" in data.columns else ("symbol", "size"),
        median_amount=("amount", "median") if "amount" in data.columns else ("symbol", "size"),
        avg_volume=("volume", "mean") if "volume" in data.columns else ("symbol", "size"),
        avg_turn=("turn", "mean") if "turn" in data.columns else ("symbol", "size"),
        feature_days=("symbol", "size"),
    )
    grouped = grouped.sort_values("avg_amount", ascending=False, na_position="last").reset_index(drop=True)
    grouped["liquidity_rank"] = np.arange(1, len(grouped) + 1)
    grouped["universe_bucket"] = np.select(
        [
            grouped["liquidity_rank"].le(300),
            grouped["liquidity_rank"].le(700),
        ],
        ["top300_in_1000", "middle301_700"],
        default="longtail701_1000",
    )
    pct = grouped["avg_amount"].rank(method="average", pct=True)
    grouped["liquidity_bucket"] = np.select(
        [pct.ge(0.8), pct.ge(0.4)],
        ["high_liquidity", "mid_liquidity"],
        default="low_liquidity",
    )
    return grouped


def read_direction_file(path: Path, split: str, liquidity: pd.DataFrame) -> pd.DataFrame:
    header = pd.read_csv(path, nrows=0)
    gate_cols = [col for col in header.columns if col.startswith("gate_expert_")]
    usecols = [
        col
        for col in [
            "split",
            "symbol",
            "origin_date",
            "horizon",
            "true_return",
            "pred_score",
            "score",
            "industry_supergroup",
            *gate_cols,
        ]
        if col in header.columns
    ]
    frame = pd.read_csv(path, usecols=usecols)
    if "split" in frame.columns:
        frame = frame[frame["split"].astype(str).eq(split)].copy()
    if frame.empty:
        return frame
    if "pred_score" not in frame.columns and "score" in frame.columns:
        frame = frame.rename(columns={"score": "pred_score"})
    frame["symbol"] = frame["symbol"].astype(str)
    frame["origin_date"] = pd.to_datetime(frame["origin_date"], errors="coerce")
    frame["horizon"] = pd.to_numeric(frame["horizon"], errors="coerce")
    frame["true_return"] = pd.to_numeric(frame["true_return"], errors="coerce")
    frame["pred_score"] = pd.to_numeric(frame["pred_score"], errors="coerce")
    frame = frame.dropna(subset=["symbol", "origin_date", "horizon", "true_return", "pred_score"]).copy()
    frame["horizon"] = frame["horizon"].astype(int)
    if "industry_supergroup" not in frame.columns:
        frame["industry_supergroup"] = "unknown"
    frame["industry_supergroup"] = frame["industry_supergroup"].fillna("unknown").astype(str)
    frame["seed"] = parse_seed(path)
    frame["analysis_label"] = "P95b scale1000 seed" + frame["seed"].astype(str)
    frame["source_file"] = path.name

    if not liquidity.empty:
        frame = frame.merge(
            liquidity[
                [
                    "symbol",
                    "avg_amount",
                    "median_amount",
                    "avg_volume",
                    "avg_turn",
                    "liquidity_rank",
                    "universe_bucket",
                    "liquidity_bucket",
                ]
            ],
            on="symbol",
            how="left",
        )
    for col, default in [
        ("universe_bucket", "unknown_universe"),
        ("liquidity_bucket", "unknown_liquidity"),
    ]:
        if col not in frame.columns:
            frame[col] = default
        frame[col] = frame[col].fillna(default).astype(str)
    for col in ["avg_amount", "median_amount", "avg_volume", "avg_turn", "liquidity_rank"]:
        if col not in frame.columns:
            frame[col] = np.nan

    for col in gate_cols:
        frame[col] = pd.to_numeric(frame[col], errors="coerce")
    if gate_cols:
        gate = frame[gate_cols].fillna(0).clip(lower=0)
        gate_sum = gate.sum(axis=1).replace(0, np.nan)
        probs = gate.div(gate_sum, axis=0).fillna(0)
        entropy = -(probs * np.log(probs.replace(0, np.nan))).sum(axis=1).fillna(0)
        frame["gate_entropy"] = entropy
        frame["gate_expert_spread"] = probs.max(axis=1) - probs.min(axis=1)
        frame["dominant_expert"] = probs.idxmax(axis=1).str.replace("gate_", "", regex=False)
    else:
        frame["gate_entropy"] = np.nan
        frame["gate_expert_spread"] = np.nan
        frame["dominant_expert"] = "unknown"
    return frame


def spearman_rankic(group: pd.DataFrame) -> float:
    if len(group) < 2:
        return float("nan")
    pred = group["pred_score"].rank(method="average")
    true = group["true_return"].rank(method="average")
    value = pred.corr(true)
    return float(value) if value is not None and math.isfinite(value) else float("nan")


def build_ensemble(frame: pd.DataFrame) -> pd.DataFrame:
    if frame.empty:
        return frame
    rank_keys = ["analysis_label", "origin_date", "horizon"]
    ranked = frame.copy()
    ranked["date_rank_score"] = ranked.groupby(rank_keys, sort=False)["pred_score"].rank(method="average", pct=True) - 0.5
    keys = ["symbol", "origin_date", "horizon"]
    out = ranked.groupby(keys, as_index=False).agg(
        true_return=("true_return", "mean"),
        pred_score=("date_rank_score", "mean"),
        seed_count=("seed", "nunique"),
        industry_supergroup=("industry_supergroup", "first"),
        universe_bucket=("universe_bucket", "first"),
        liquidity_bucket=("liquidity_bucket", "first"),
        avg_amount=("avg_amount", "first"),
        avg_volume=("avg_volume", "first"),
        avg_turn=("avg_turn", "first"),
        gate_entropy=("gate_entropy", "mean"),
        gate_expert_spread=("gate_expert_spread", "mean"),
        dominant_expert=("dominant_expert", lambda s: s.value_counts().index[0] if len(s) else "unknown"),
    )
    out["seed"] = "rank_mean"
    out["analysis_label"] = "P95b scale1000 rank_mean_ensemble"
    out["source_file"] = "rank_mean_ensemble"
    return out


def rankic_by_slice(frame: pd.DataFrame, slice_col: str, min_assets: int, min_dates: int) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    if frame.empty:
        return pd.DataFrame()
    for (label, horizon, slice_value, date), group in frame.groupby(
        ["analysis_label", "horizon", slice_col, "origin_date"], sort=False
    ):
        if len(group) < min_assets:
            continue
        value = spearman_rankic(group)
        if math.isfinite(value):
            rows.append(
                {
                    "analysis_label": label,
                    "horizon": int(horizon),
                    "slice_type": slice_col,
                    "slice_value": slice_value,
                    "origin_date": date,
                    "rankic": value,
                    "asset_count": len(group),
                }
            )
    daily = pd.DataFrame(rows)
    if daily.empty:
        return daily
    summary = daily.groupby(["analysis_label", "horizon", "slice_type", "slice_value"], as_index=False).agg(
        mean_rankic=("rankic", "mean"),
        std_rankic=("rankic", "std"),
        date_count=("origin_date", "nunique"),
        mean_assets_per_date=("asset_count", "mean"),
    )
    summary = summary[summary["date_count"].ge(min_dates)].copy()
    return summary.sort_values(["analysis_label", "horizon", "slice_type", "mean_rankic"])


def gate_by_slice(frame: pd.DataFrame, slice_col: str) -> pd.DataFrame:
    if frame.empty:
        return pd.DataFrame()
    rows = frame.groupby(["analysis_label", "horizon", slice_col], as_index=False).agg(
        row_count=("symbol", "size"),
        symbol_count=("symbol", "nunique"),
        mean_gate_entropy=("gate_entropy", "mean"),
        mean_gate_expert_spread=("gate_expert_spread", "mean"),
        avg_amount=("avg_amount", "mean"),
    )
    rows = rows.rename(columns={slice_col: "slice_value"})
    rows["slice_type"] = slice_col
    return rows


def file_summary(frames: list[pd.DataFrame]) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for frame in frames:
        if frame.empty:
            continue
        rows.append(
            {
                "analysis_label": frame["analysis_label"].iloc[0],
                "source_file": frame["source_file"].iloc[0],
                "row_count": len(frame),
                "symbol_count": frame["symbol"].nunique(),
                "date_count": frame["origin_date"].nunique(),
                "horizons": ",".join(str(h) for h in sorted(frame["horizon"].unique())),
                "mean_gate_entropy": frame["gate_entropy"].mean(),
                "mean_gate_expert_spread": frame["gate_expert_spread"].mean(),
            }
        )
    return pd.DataFrame(rows)


def write_report(
    output_prefix: str,
    files: list[Path],
    file_rows: pd.DataFrame,
    rankic_summary: pd.DataFrame,
    gate_summary: pd.DataFrame,
) -> None:
    output = Path(output_prefix)
    report_path = output.with_name(output.name + "_report.md")
    worst = rankic_summary.sort_values("mean_rankic").head(30) if not rankic_summary.empty else rankic_summary
    ensemble = rankic_summary[rankic_summary["analysis_label"].astype(str).str.contains("ensemble", na=False)].copy()
    lines = [
        "# P99 P95b Scale=1000 Failure Diagnostic",
        "",
        "## Purpose",
        "",
        "This diagnostic checks whether the P92/P94 condition-to-hidden Transformer-MoE loses performance at scale=1000 because of industry heterogeneity, liquidity/long-tail symbols, or gate behavior.",
        "",
        "## Inputs",
        "",
        *[f"- `{path}`" for path in files],
        "",
        "## File Summary",
        "",
        markdown_table(
            file_rows,
            [
                "analysis_label",
                "row_count",
                "symbol_count",
                "date_count",
                "horizons",
                "mean_gate_entropy",
                "mean_gate_expert_spread",
            ],
        ),
        "",
        "## Ensemble Slice RankIC",
        "",
        markdown_table(
            ensemble,
            [
                "analysis_label",
                "horizon",
                "slice_type",
                "slice_value",
                "mean_rankic",
                "std_rankic",
                "date_count",
                "mean_assets_per_date",
            ],
            max_rows=80,
        ),
        "",
        "## Worst Slices",
        "",
        markdown_table(
            worst,
            [
                "analysis_label",
                "horizon",
                "slice_type",
                "slice_value",
                "mean_rankic",
                "std_rankic",
                "date_count",
                "mean_assets_per_date",
            ],
        ),
        "",
        "## Gate Slices",
        "",
        markdown_table(
            gate_summary.sort_values(["analysis_label", "horizon", "slice_type", "slice_value"]),
            [
                "analysis_label",
                "horizon",
                "slice_type",
                "slice_value",
                "row_count",
                "symbol_count",
                "mean_gate_entropy",
                "mean_gate_expert_spread",
                "avg_amount",
            ],
            max_rows=120,
        ),
        "",
        "## Interpretation Guide",
        "",
        "- If `longtail701_1000` or `low_liquidity` slices have much lower RankIC than `top300_in_1000`, the scale failure is likely a long-tail/liquidity noise problem.",
        "- If one `industry_supergroup` dominates the bad slices, the scale failure is likely industry heterogeneity rather than a global model failure.",
        "- If gate entropy drops in bad slices, the condition adapter or route prior may be over-specializing at scale=1000.",
        "",
    ]
    report_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    files = collect_direction_files(args)
    output = Path(args.output_prefix)
    if not files:
        raise SystemExit(f"No direction files matched: {args.pattern}")
    liquidity = load_liquidity(Path(args.features), args.liquidity_split)
    frames = [read_direction_file(path, args.split, liquidity) for path in files]
    frames = [frame for frame in frames if not frame.empty]
    if not frames:
        raise SystemExit("Direction files produced no usable rows.")
    combined = pd.concat(frames, ignore_index=True)
    analysis_frames = [combined]
    if args.build_ensemble:
        analysis_frames.append(build_ensemble(combined))
    analysis = pd.concat(analysis_frames, ignore_index=True)

    slice_cols = ["industry_supergroup", "universe_bucket", "liquidity_bucket"]
    rankic_parts = [rankic_by_slice(analysis, col, args.min_assets, args.min_dates) for col in slice_cols]
    rankic_summary = pd.concat([part for part in rankic_parts if not part.empty], ignore_index=True)
    gate_summary = pd.concat([gate_by_slice(analysis, col) for col in slice_cols], ignore_index=True)
    files_frame = file_summary(frames)

    files_frame.to_csv(output.with_name(output.name + "_file_summary.csv"), index=False)
    rankic_summary.to_csv(output.with_name(output.name + "_rankic_by_slice.csv"), index=False)
    gate_summary.to_csv(output.with_name(output.name + "_gate_by_slice.csv"), index=False)
    write_report(args.output_prefix, files, files_frame, rankic_summary, gate_summary)
    print(f"wrote {output.with_name(output.name + '_file_summary.csv')}")
    print(f"wrote {output.with_name(output.name + '_rankic_by_slice.csv')}")
    print(f"wrote {output.with_name(output.name + '_gate_by_slice.csv')}")
    print(f"wrote {output.with_name(output.name + '_report.md')}")


if __name__ == "__main__":
    main()
