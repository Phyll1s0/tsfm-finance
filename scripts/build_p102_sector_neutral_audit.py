from __future__ import annotations

import argparse
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
METRICS_DIR = PROJECT_ROOT / "results" / "metrics"
DEFAULT_LABELS = PROJECT_ROOT / "configs" / "p87_industry_expert_labels.csv"


DEFAULT_PATTERNS = [
    "p87_industry_prior_moe_all_a_300_h5_h20_h30_ctx60_p15s15_dm16_l1_e6_p92_*seed*_directions.csv",
    "p87_industry_prior_moe_all_a_300_h5_h20_h30_ctx60_p15s15_dm16_l1_e6_*p96_condition_adapter*seed*_directions.csv",
    "p87_industry_prior_moe_all_a_1000_h5_h20_h30_ctx60_p15s15_dm16_l1_e6_*p95b_scale1000*seed*_directions.csv",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="P102 sector-neutral RankIC and exposure-guard audit.")
    parser.add_argument("--metrics-dir", type=Path, default=METRICS_DIR)
    parser.add_argument("--patterns", nargs="+", default=DEFAULT_PATTERNS)
    parser.add_argument("--industry-labels", type=Path, default=DEFAULT_LABELS)
    parser.add_argument("--industry-column", default="industry_supergroup")
    parser.add_argument("--split", default="test")
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--max-industry-share", type=float, default=0.35)
    parser.add_argument("--cost-bps", type=float, default=10.0)
    parser.add_argument("--min-assets", type=int, default=50)
    parser.add_argument("--output-prefix", default=str(METRICS_DIR / "p102_sector_neutral_audit"))
    return parser.parse_args()


def read_csv(path: Path, **kwargs: object) -> pd.DataFrame:
    return pd.read_csv(path, **kwargs)


def parse_run(path: Path) -> dict[str, str]:
    name = path.name
    scale_match = re.search(r"_all_a_(\d+)_", name)
    seed_match = re.search(r"_seed(\d+)", name)
    if "p96_condition_adapter" in name:
        family = "P96 no-prior adapter"
    elif "p95b_scale1000" in name:
        family = "P95b scale1000 adapter"
    elif "p94_seed2026_confirm" in name or "p92_supergroup_condition_adapter" in name:
        family = "P92/P94 weak-prior adapter"
    else:
        family = "Other"
    return {
        "family": family,
        "scale": scale_match.group(1) if scale_match else "unknown",
        "seed": seed_match.group(1) if seed_match else "unknown",
        "run_id": name.replace("_directions.csv", ""),
    }


def collect_files(metrics_dir: Path, patterns: list[str]) -> list[Path]:
    files: list[Path] = []
    seen: set[Path] = set()
    for pattern in patterns:
        for path in sorted(metrics_dir.glob(pattern)):
            if path not in seen:
                seen.add(path)
                files.append(path)
    return files


def load_labels(path: Path, industry_column: str) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame(columns=["symbol", industry_column])
    labels = pd.read_csv(path)
    if industry_column not in labels.columns:
        return pd.DataFrame(columns=["symbol", industry_column])
    out = labels[["symbol", industry_column]].copy()
    out["symbol"] = out["symbol"].astype(str)
    out[industry_column] = out[industry_column].fillna("unknown").astype(str)
    return out.drop_duplicates("symbol", keep="last")


def load_direction(path: Path, split: str, labels: pd.DataFrame, industry_column: str) -> pd.DataFrame:
    meta = parse_run(path)
    header = pd.read_csv(path, nrows=0)
    usecols = [
        col
        for col in ["split", "symbol", "origin_date", "horizon", "true_return", "pred_score", "score", industry_column]
        if col in header.columns
    ]
    frame = pd.read_csv(path, usecols=usecols)
    if "split" in frame.columns:
        frame = frame[frame["split"].astype(str).eq(split)].copy()
    if "pred_score" not in frame.columns:
        frame = frame.rename(columns={"score": "pred_score"})
    frame["symbol"] = frame["symbol"].astype(str)
    frame["origin_date"] = pd.to_datetime(frame["origin_date"], errors="coerce")
    frame["horizon"] = pd.to_numeric(frame["horizon"], errors="coerce")
    frame["true_return"] = pd.to_numeric(frame["true_return"], errors="coerce")
    frame["pred_score"] = pd.to_numeric(frame["pred_score"], errors="coerce")
    frame = frame.dropna(subset=["symbol", "origin_date", "horizon", "true_return", "pred_score"]).copy()
    frame["horizon"] = frame["horizon"].astype(int)
    if industry_column not in frame.columns:
        frame = frame.merge(labels, on="symbol", how="left")
    else:
        frame = frame.merge(labels, on="symbol", how="left", suffixes=("", "_label"))
        label_col = f"{industry_column}_label"
        if label_col in frame.columns:
            frame[industry_column] = frame[industry_column].where(frame[industry_column].notna(), frame[label_col])
            frame = frame.drop(columns=[label_col])
    frame[industry_column] = frame[industry_column].fillna("unknown").astype(str)
    for key, value in meta.items():
        frame[key] = value
    rank_keys = ["run_id", "origin_date", "horizon"]
    neutral_keys = ["run_id", "origin_date", "horizon", industry_column]
    frame["raw_rank_score"] = frame.groupby(rank_keys, sort=False)["pred_score"].rank(method="average", pct=True) - 0.5
    frame["sector_neutral_score"] = (
        frame.groupby(neutral_keys, sort=False)["pred_score"].rank(method="average", pct=True) - 0.5
    )
    return frame[
        [
            "family",
            "scale",
            "seed",
            "run_id",
            "symbol",
            "origin_date",
            "horizon",
            "true_return",
            industry_column,
            "raw_rank_score",
            "sector_neutral_score",
        ]
    ].copy()


def build_ensemble(frame: pd.DataFrame, industry_column: str) -> pd.DataFrame:
    keys = ["family", "scale", "symbol", "origin_date", "horizon"]
    grouped = frame.groupby(keys, as_index=False).agg(
        true_return=("true_return", "mean"),
        industry=(industry_column, "first"),
        seed_count=("seed", "nunique"),
        raw_rank_score=("raw_rank_score", "mean"),
        sector_neutral_score=("sector_neutral_score", "mean"),
    )
    grouped[industry_column] = grouped.pop("industry")
    for score_col in ["raw_rank_score", "sector_neutral_score"]:
        grouped[score_col] = (
            grouped.groupby(["family", "scale", "origin_date", "horizon"], sort=False)[score_col]
            .rank(method="average", pct=True)
            .sub(0.5)
        )
    return grouped


def daily_rankic(frame: pd.DataFrame, industry_column: str, min_assets: int) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for score_col, score_name in [
        ("raw_rank_score", "raw"),
        ("sector_neutral_score", "sector_neutral"),
    ]:
        for key, group in frame.groupby(["family", "scale", "horizon", "origin_date"], sort=False):
            family, scale, horizon, origin_date = key
            clean = group.drop_duplicates("symbol").dropna(subset=[score_col, "true_return"])
            if len(clean) < min_assets or clean[score_col].nunique() < 2 or clean["true_return"].nunique() < 2:
                continue
            rankic = clean[score_col].rank(method="average").corr(clean["true_return"].rank(method="average"))
            if pd.isna(rankic):
                continue
            rows.append(
                {
                    "family": family,
                    "scale": scale,
                    "horizon": int(horizon),
                    "origin_date": pd.Timestamp(origin_date),
                    "score_type": score_name,
                    "asset_count": int(len(clean)),
                    "industry_count": int(clean[industry_column].nunique()),
                    "rankic": float(rankic),
                }
            )
    return pd.DataFrame(rows)


def choose_capped(group: pd.DataFrame, score_col: str, industry_column: str, top_k: int, max_share: float) -> pd.DataFrame:
    cap = max(1, int(math.floor(top_k * max_share)))
    chosen: list[int] = []
    counts: dict[str, int] = {}
    ordered = group.sort_values([score_col, "symbol"], ascending=[False, True], kind="mergesort")
    for idx, row in ordered.iterrows():
        industry = str(row[industry_column])
        if counts.get(industry, 0) >= cap:
            continue
        chosen.append(idx)
        counts[industry] = counts.get(industry, 0) + 1
        if len(chosen) >= min(top_k, len(ordered)):
            break
    if len(chosen) < min(top_k, len(ordered)):
        for idx in ordered.index:
            if idx in chosen:
                continue
            chosen.append(idx)
            if len(chosen) >= min(top_k, len(ordered)):
                break
    return group.loc[chosen].copy()


def event_rows(frame: pd.DataFrame, industry_column: str, top_k: int, max_share: float) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    strategies = [
        ("raw_top20", "raw_rank_score", False),
        ("sector_neutral_top20", "sector_neutral_score", False),
        ("raw_industry_capped_top20", "raw_rank_score", True),
    ]
    for (family, scale, horizon, origin_date), group in frame.groupby(
        ["family", "scale", "horizon", "origin_date"], sort=False
    ):
        clean = group.drop_duplicates("symbol").dropna(subset=["true_return", "raw_rank_score", "sector_neutral_score"])
        if len(clean) < top_k:
            continue
        for strategy, score_col, capped in strategies:
            if capped:
                selected = choose_capped(clean, score_col, industry_column, top_k, max_share)
            else:
                selected = clean.sort_values([score_col, "symbol"], ascending=[False, True], kind="mergesort").head(top_k)
            industry_shares = selected[industry_column].value_counts(normalize=True)
            rows.append(
                {
                    "family": family,
                    "scale": scale,
                    "horizon": int(horizon),
                    "origin_date": pd.Timestamp(origin_date),
                    "target_end": pd.Timestamp(origin_date) + pd.offsets.BDay(int(horizon)),
                    "strategy": strategy,
                    "selected_count": int(len(selected)),
                    "gross_return": float(selected["true_return"].mean()),
                    "top_industry_share": float(industry_shares.iloc[0]) if not industry_shares.empty else np.nan,
                    "top_industry": str(industry_shares.index[0]) if not industry_shares.empty else "unknown",
                    "industry_hhi": float((industry_shares**2).sum()) if not industry_shares.empty else np.nan,
                    "symbols": tuple(selected["symbol"].astype(str).tolist()),
                }
            )
    return pd.DataFrame(rows)


def summarize_nonoverlap(events: pd.DataFrame, cost_bps: float) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for key, group in events.sort_values("origin_date").groupby(["family", "scale", "horizon", "strategy"], sort=False):
        family, scale, horizon, strategy = key
        selected_rows: list[dict[str, object]] = []
        previous_symbols: set[str] | None = None
        last_end: pd.Timestamp | None = None
        for _, row in group.iterrows():
            origin = pd.Timestamp(row["origin_date"])
            if last_end is not None and origin < last_end:
                continue
            symbols = set(row["symbols"])
            if previous_symbols is None:
                turnover = 1.0
            else:
                turnover = 1.0 - len(symbols & previous_symbols) / max(len(symbols), 1)
            net = float(row["gross_return"]) - turnover * cost_bps / 10_000.0
            selected_rows.append(
                {
                    "net_return": net,
                    "turnover": turnover,
                    "top_industry_share": float(row["top_industry_share"]),
                    "industry_hhi": float(row["industry_hhi"]),
                }
            )
            previous_symbols = symbols
            last_end = pd.Timestamp(row["target_end"])
        if not selected_rows:
            continue
        frame = pd.DataFrame(selected_rows)
        rows.append(
            {
                "family": family,
                "scale": scale,
                "horizon": int(horizon),
                "strategy": strategy,
                "window_count": int(len(frame)),
                "mean_net_return": float(frame["net_return"].mean()),
                "positive_rate": float((frame["net_return"] > 0).mean()),
                "mean_turnover": float(frame["turnover"].mean()),
                "mean_top_industry_share": float(frame["top_industry_share"].mean()),
                "mean_industry_hhi": float(frame["industry_hhi"].mean()),
            }
        )
    return pd.DataFrame(rows)


def summarize_rankic(daily: pd.DataFrame) -> pd.DataFrame:
    if daily.empty:
        return daily
    return (
        daily.groupby(["family", "scale", "horizon", "score_type"], as_index=False)
        .agg(
            date_count=("origin_date", "nunique"),
            mean_asset_count=("asset_count", "mean"),
            mean_industry_count=("industry_count", "mean"),
            mean_rankic=("rankic", "mean"),
            positive_rankic_rate=("rankic", lambda s: float((s > 0).mean())),
        )
        .sort_values(["family", "scale", "horizon", "score_type"])
    )


def markdown_table(frame: pd.DataFrame, columns: list[str]) -> str:
    if frame.empty:
        return "(empty)"
    view = frame[[col for col in columns if col in frame.columns]].copy()
    headers = [str(column) for column in view.columns]
    lines = ["|" + "|".join(headers) + "|", "|" + "|".join(["---"] * len(headers)) + "|"]
    for _, row in view.iterrows():
        vals = []
        for col in view.columns:
            value = row[col]
            if isinstance(value, float):
                vals.append(f"{value:.6g}")
            else:
                vals.append(str(value))
        lines.append("|" + "|".join(vals) + "|")
    return "\n".join(lines)


def write_report(prefix: Path, files: list[Path], rankic: pd.DataFrame, econ: pd.DataFrame) -> None:
    report = prefix.with_suffix(".md")
    rank_pivot = rankic.pivot_table(
        index=["family", "scale", "score_type"], columns="horizon", values="mean_rankic"
    ).reset_index()
    econ_focus = econ[econ["strategy"].isin(["raw_top20", "sector_neutral_top20", "raw_industry_capped_top20"])].copy()
    lines = [
        "# P102 Sector-Neutral and Industry-Guard Audit",
        "",
        "This audit asks whether the MoE/adapter signal remains after removing broad industry exposure, and whether a simple industry exposure guard keeps useful top-k economics.",
        "",
        "## Matched Files",
        "",
        *(f"- {path.name}" for path in files),
        "",
        "## Sector-Neutral RankIC",
        "",
        markdown_table(rank_pivot, ["family", "scale", "score_type", 5, 20, 30]),
        "",
        "## Nonoverlap Top20 Economics With 10bps Cost",
        "",
        markdown_table(
            econ_focus,
            [
                "family",
                "scale",
                "horizon",
                "strategy",
                "window_count",
                "mean_net_return",
                "positive_rate",
                "mean_turnover",
                "mean_top_industry_share",
                "mean_industry_hhi",
            ],
        ),
        "",
        "## Interpretation",
        "",
        "- If sector-neutral RankIC stays positive, the signal is not only broad industry exposure.",
        "- If the industry-capped Top20 lowers concentration without destroying net return, it is a useful paper-side risk-control experiment.",
        "- This is not a new trained model; it is a post-hoc audit of already trained P92/P96/P95b predictions.",
        "",
    ]
    report.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    prefix = Path(args.output_prefix)
    prefix.parent.mkdir(parents=True, exist_ok=True)
    files = collect_files(args.metrics_dir, args.patterns)
    labels = load_labels(args.industry_labels, args.industry_column)
    frames = [load_direction(path, args.split, labels, args.industry_column) for path in files]
    if not frames:
        prefix.with_suffix(".md").write_text("No matching direction files found.\n", encoding="utf-8")
        return
    directions = pd.concat(frames, ignore_index=True)
    ensemble = build_ensemble(directions, args.industry_column)
    daily = daily_rankic(ensemble, args.industry_column, args.min_assets)
    rankic = summarize_rankic(daily)
    events = event_rows(ensemble, args.industry_column, args.top_k, args.max_industry_share)
    econ = summarize_nonoverlap(events, args.cost_bps)
    rankic.to_csv(f"{args.output_prefix}_rankic_summary.csv", index=False, float_format="%.12g")
    econ.to_csv(f"{args.output_prefix}_economic_summary.csv", index=False, float_format="%.12g")
    pd.DataFrame({"source_file": [str(path) for path in files]}).to_csv(
        f"{args.output_prefix}_file_summary.csv", index=False
    )
    write_report(prefix, files, rankic, econ)
    print(f"wrote {args.output_prefix}_rankic_summary.csv")
    print(f"wrote {args.output_prefix}_economic_summary.csv")
    print(f"wrote {prefix.with_suffix('.md')}")


if __name__ == "__main__":
    main()
