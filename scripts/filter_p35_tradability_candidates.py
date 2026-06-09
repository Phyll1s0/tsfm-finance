#!/usr/bin/env python3
"""P35 tradability-aware filter for P34 latest all-A research scores."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--scores",
        default="results/scores/p34_latest_all_a_deployment_scores.csv",
        help="P34 score CSV.",
    )
    parser.add_argument(
        "--out-csv",
        default="results/scores/p35_tradability_filtered_candidates.csv",
    )
    parser.add_argument(
        "--out-report",
        default="results/metrics/p35_tradability_filtered_report.md",
    )
    parser.add_argument("--top-k", type=int, default=30)
    parser.add_argument("--board-cap", type=int, default=6)
    parser.add_argument("--min-close", type=float, default=3.0)
    parser.add_argument("--min-amount", type=float, default=30_000_000.0)
    return parser.parse_args()


def st_like(name: object) -> bool:
    text = "" if pd.isna(name) else str(name).upper()
    return "ST" in text or "退" in text


def build_reasons(row: pd.Series, latest_date: pd.Timestamp, min_close: float, min_amount: float) -> str:
    reasons: list[str] = []
    if row["is_st_like"]:
        reasons.append("st_or_delisting_risk")
    if row["date"] < latest_date:
        reasons.append("stale_latest_date")
    if row["close"] < min_close:
        reasons.append("low_price")
    if row["amount_proxy"] < min_amount:
        reasons.append("low_liquidity")
    return ";".join(reasons)


def board_balanced_top(df: pd.DataFrame, top_k: int, board_cap: int) -> pd.DataFrame:
    chosen: list[pd.DataFrame] = []
    board_counts: dict[str, int] = {}
    for _, row in df.sort_values("p34_rank").iterrows():
        board = str(row.get("board_group", "unknown"))
        if board_counts.get(board, 0) >= board_cap:
            continue
        chosen.append(row.to_frame().T)
        board_counts[board] = board_counts.get(board, 0) + 1
        if len(chosen) >= top_k:
            break
    if not chosen:
        return df.head(0).copy()
    out = pd.concat(chosen, ignore_index=True)
    out.insert(0, "p35_board_balanced_rank", range(1, len(out) + 1))
    return out


def to_markdown(df: pd.DataFrame, columns: list[str], max_rows: int) -> str:
    if df.empty:
        return "_No rows._"
    shown = df.loc[:, [c for c in columns if c in df.columns]].head(max_rows)
    return shown.to_markdown(index=False, floatfmt=".6f")


def main() -> None:
    args = parse_args()
    scores_path = Path(args.scores)
    out_csv = Path(args.out_csv)
    out_report = Path(args.out_report)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    out_report.parent.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(scores_path)
    if df.empty:
        raise SystemExit(f"empty score file: {scores_path}")

    df["date"] = pd.to_datetime(df["date"])
    latest_date = df["date"].max()
    df["name"] = df.get("name", "").fillna("")
    df["amount_proxy"] = df["close"].astype(float) * df["volume"].astype(float)
    df["is_st_like"] = df["name"].map(st_like)
    df["p35_exclusion_reason"] = df.apply(
        build_reasons,
        axis=1,
        latest_date=latest_date,
        min_close=args.min_close,
        min_amount=args.min_amount,
    )
    df["p35_tradable"] = df["p35_exclusion_reason"].eq("")

    filtered = df[df["p35_tradable"]].sort_values("p34_rank").copy()
    filtered.insert(0, "p35_filtered_rank", range(1, len(filtered) + 1))
    balanced = board_balanced_top(filtered, args.top_k, args.board_cap)

    top_filtered = filtered.head(args.top_k).copy()
    top_filtered["p35_list"] = "filtered"
    balanced["p35_list"] = "board_balanced"
    combined = pd.concat([top_filtered, balanced], ignore_index=True, sort=False)
    combined.to_csv(out_csv, index=False)

    rejected_top = df[df["p34_rank"] <= args.top_k]
    rejected_top = rejected_top[~rejected_top["p35_tradable"]].copy()

    reason_counts = (
        df.loc[~df["p35_tradable"], "p35_exclusion_reason"]
        .str.split(";")
        .explode()
        .value_counts()
        .rename_axis("reason")
        .reset_index(name="count")
    )
    board_counts = filtered.head(args.top_k)["board_group"].value_counts().rename_axis("board").reset_index(name="count")
    balanced_board_counts = (
        balanced["board_group"].value_counts().rename_axis("board").reset_index(name="count")
    )

    cols = [
        "p35_filtered_rank",
        "p35_board_balanced_rank",
        "p34_rank",
        "symbol",
        "name",
        "board_group",
        "date",
        "close",
        "amount_proxy",
        "p34_percentile",
        "rank_h5",
        "rank_h20",
        "rank_h30",
        "p35_exclusion_reason",
    ]
    report = [
        "# P35 Tradability-aware P34 Filter",
        "",
        "This is a research ranking and risk-filtering demo, not investment advice.",
        "",
        "## Filter Rules",
        "",
        f"- require latest date: `{latest_date.date()}`",
        f"- exclude ST / delisting-like names: `True`",
        f"- min close: `{args.min_close}`",
        f"- min amount proxy: `{args.min_amount:.0f}`",
        f"- board-balanced cap: `{args.board_cap}` per board",
        "",
        "## Coverage",
        "",
        f"- input rows: `{len(df)}`",
        f"- tradable rows: `{len(filtered)}`",
        f"- rejected rows: `{len(df) - len(filtered)}`",
        f"- rejected among P34 Top {args.top_k}: `{len(rejected_top)}`",
        "",
        "## Rejection Reasons",
        "",
        to_markdown(reason_counts, ["reason", "count"], 20),
        "",
        "## Top Filtered Candidates",
        "",
        to_markdown(top_filtered, cols, args.top_k),
        "",
        "## Board-balanced Candidates",
        "",
        to_markdown(balanced, cols, args.top_k),
        "",
        "## Filtered Top Board Counts",
        "",
        to_markdown(board_counts, ["board", "count"], 20),
        "",
        "## Board-balanced Board Counts",
        "",
        to_markdown(balanced_board_counts, ["board", "count"], 20),
        "",
        "## Rejected From Original P34 Top List",
        "",
        to_markdown(rejected_top, cols, args.top_k),
        "",
    ]
    out_report.write_text("\n".join(report), encoding="utf-8")
    print(f"Saved filtered candidates: {out_csv}")
    print(f"Saved report: {out_report}")
    print(f"tradable={len(filtered)} rejected={len(df) - len(filtered)} rejected_top{args.top_k}={len(rejected_top)}")
    print(top_filtered[["p35_filtered_rank", "p34_rank", "symbol", "name", "board_group", "close", "amount_proxy"]].head(10).to_string(index=False))


if __name__ == "__main__":
    main()
