#!/usr/bin/env python3
"""Create a pending-label ledger for P35 latest all-A research candidates."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CANDIDATES = PROJECT_ROOT / "results" / "scores" / "p35_tradability_filtered_candidates.csv"
DEFAULT_SIGNAL_LEDGER = PROJECT_ROOT / "results" / "paper_trading" / "p39_p35_candidate_signal_ledger.csv"
DEFAULT_PORTFOLIO_LEDGER = PROJECT_ROOT / "results" / "paper_trading" / "p39_p35_candidate_portfolio_ledger.csv"
DEFAULT_REPORT = PROJECT_ROOT / "results" / "metrics" / "p39_p35_candidate_ledger_report.md"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Record P35 all-A research candidates before future h5/h20/h30 labels are known."
    )
    parser.add_argument("--candidates", default=str(DEFAULT_CANDIDATES))
    parser.add_argument("--signal-ledger", default=str(DEFAULT_SIGNAL_LEDGER))
    parser.add_argument("--portfolio-ledger", default=str(DEFAULT_PORTFOLIO_LEDGER))
    parser.add_argument("--report", default=str(DEFAULT_REPORT))
    parser.add_argument("--horizons", type=int, nargs="+", default=[5, 20, 30])
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument(
        "--replace-date",
        action="store_true",
        help="Replace existing rows for the same as_of/list/horizon before writing.",
    )
    return parser.parse_args()


def target_due_date(as_of: pd.Timestamp, horizon: int) -> pd.Timestamp:
    return pd.Timestamp(as_of) + pd.offsets.BDay(int(horizon))


def read_existing(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path)


def stable_write(frame: pd.DataFrame, path: Path, sort_cols: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    cols = [col for col in sort_cols if col in frame.columns]
    out = frame.sort_values(cols).reset_index(drop=True) if cols else frame.copy()
    out.to_csv(path, index=False, float_format="%.12g")


def upsert(existing: pd.DataFrame, new_rows: pd.DataFrame, key_cols: list[str], replace: bool) -> pd.DataFrame:
    if existing.empty:
        return new_rows.copy()
    if not replace:
        combined = pd.concat([existing, new_rows], ignore_index=True)
        return combined.drop_duplicates(key_cols, keep="first")
    key = new_rows[key_cols].drop_duplicates()
    filtered = existing.merge(key.assign(__drop=True), on=key_cols, how="left")
    filtered = filtered[filtered["__drop"].isna()].drop(columns=["__drop"])
    return pd.concat([filtered, new_rows], ignore_index=True)


def normalize_candidates(path: Path) -> pd.DataFrame:
    data = pd.read_csv(path)
    if data.empty:
        raise SystemExit(f"candidate file is empty: {path}")
    data["date"] = pd.to_datetime(data["date"])
    data["p35_list"] = data["p35_list"].fillna("filtered")
    data["entry_close"] = pd.to_numeric(data["close"], errors="coerce")
    data["entry_volume"] = pd.to_numeric(data["volume"], errors="coerce")
    data["entry_amount_proxy"] = pd.to_numeric(data["amount_proxy"], errors="coerce")
    data["p35_list_rank"] = np.nan
    filtered_mask = data["p35_list"].eq("filtered")
    balanced_mask = data["p35_list"].eq("board_balanced")
    data.loc[filtered_mask, "p35_list_rank"] = pd.to_numeric(data.loc[filtered_mask, "p35_filtered_rank"], errors="coerce")
    data.loc[balanced_mask, "p35_list_rank"] = pd.to_numeric(
        data.loc[balanced_mask, "p35_board_balanced_rank"], errors="coerce"
    )
    return data.sort_values(["p35_list", "p35_list_rank", "p34_rank", "symbol"]).reset_index(drop=True)


def build_signal_rows(candidates: pd.DataFrame, horizons: list[int]) -> pd.DataFrame:
    rows: list[pd.DataFrame] = []
    for horizon in horizons:
        frame = candidates.copy()
        frame["horizon"] = int(horizon)
        frame["as_of_date"] = frame["date"].dt.date.astype(str)
        frame["due_date"] = frame["date"].map(lambda value: target_due_date(value, horizon).date().isoformat())
        frame["model"] = "P34/P35 all-A cost-aware selector"
        frame["strategy"] = "research_ranking"
        frame["score"] = frame["p34_blended_score"]
        frame["horizon_rank"] = frame.get(f"rank_h{horizon}", np.nan)
        frame["horizon_percentile"] = frame.get(f"percentile_h{horizon}", np.nan)
        frame["status"] = "pending_label"
        frame["exit_close"] = np.nan
        frame["realized_return"] = np.nan
        frame["net_realized_return_10bps"] = np.nan
        rows.append(frame)
    combined = pd.concat(rows, ignore_index=True)
    keep = [
        "as_of_date",
        "due_date",
        "model",
        "strategy",
        "p35_list",
        "horizon",
        "symbol",
        "name",
        "market",
        "board_group",
        "entry_close",
        "entry_volume",
        "entry_amount_proxy",
        "score",
        "p34_rank",
        "p35_list_rank",
        "p34_percentile",
        "horizon_rank",
        "horizon_percentile",
        "rank_h5",
        "rank_h20",
        "rank_h30",
        "status",
        "exit_close",
        "realized_return",
        "net_realized_return_10bps",
    ]
    return combined[keep]


def build_portfolio_rows(signals: pd.DataFrame, top_k: int) -> pd.DataFrame:
    rows: list[pd.DataFrame] = []
    for keys, group in signals.groupby(["as_of_date", "model", "p35_list", "horizon"], sort=True):
        selected = group.sort_values(["p35_list_rank", "p34_rank", "symbol"]).head(top_k).copy()
        selected["portfolio_rank"] = np.arange(1, len(selected) + 1)
        selected["position_weight"] = 1.0 / len(selected) if len(selected) else np.nan
        selected["portfolio_leg"] = "long"
        selected["strategy"] = selected["p35_list"].map(
            {
                "filtered": f"p35_filtered_top{top_k}",
                "board_balanced": f"p35_board_balanced_top{top_k}",
            }
        ).fillna(f"p35_unknown_top{top_k}")
        rows.append(selected)
    combined = pd.concat(rows, ignore_index=True) if rows else signals.head(0).copy()
    keep = [
        "as_of_date",
        "due_date",
        "model",
        "strategy",
        "p35_list",
        "horizon",
        "portfolio_rank",
        "portfolio_leg",
        "symbol",
        "name",
        "market",
        "board_group",
        "entry_close",
        "entry_volume",
        "entry_amount_proxy",
        "score",
        "p34_rank",
        "p35_list_rank",
        "horizon_rank",
        "horizon_percentile",
        "position_weight",
        "status",
        "exit_close",
        "realized_return",
        "net_realized_return_10bps",
    ]
    return combined[keep]


def markdown_table(frame: pd.DataFrame, columns: list[str], max_rows: int = 20) -> str:
    if frame.empty:
        return "_No rows._"
    data = frame.loc[:, [col for col in columns if col in frame.columns]].head(max_rows).copy()
    return data.to_markdown(index=False, floatfmt=".6g")


def write_report(
    signals: pd.DataFrame,
    portfolio: pd.DataFrame,
    signal_path: Path,
    portfolio_path: Path,
    report_path: Path,
    top_k: int,
) -> None:
    latest_as_of = signals["as_of_date"].max()
    latest = portfolio[portfolio["as_of_date"] == latest_as_of].copy()
    counts = (
        portfolio.groupby(["p35_list", "horizon"], sort=True)
        .size()
        .rename("rows")
        .reset_index()
    )
    due_dates = (
        portfolio[["p35_list", "horizon", "due_date"]]
        .drop_duplicates()
        .sort_values(["p35_list", "horizon"])
    )
    lines = [
        "# P39 P35 Candidate Paper-trading Ledger",
        "",
        "This ledger records P35 research candidates before future labels are known. It is not investment advice and not a real-money order sheet.",
        "",
        f"- latest_as_of_date: `{latest_as_of}`",
        f"- top_k per list/horizon: `{top_k}`",
        f"- signal rows: `{len(signals)}`",
        f"- portfolio rows: `{len(portfolio)}`",
        f"- pending labels: `{int((portfolio['status'] == 'pending_label').sum())}`",
        "",
        "## Due Dates",
        "",
        markdown_table(due_dates, ["p35_list", "horizon", "due_date"], 20),
        "",
        "## Portfolio Row Counts",
        "",
        markdown_table(counts, ["p35_list", "horizon", "rows"], 20),
        "",
        "## Latest Filtered Top",
        "",
        markdown_table(
            latest[latest["p35_list"] == "filtered"].sort_values(["horizon", "portfolio_rank"]),
            [
                "horizon",
                "portfolio_rank",
                "symbol",
                "name",
                "board_group",
                "entry_close",
                "score",
                "horizon_rank",
                "due_date",
                "status",
            ],
            30,
        ),
        "",
        "## Latest Board-balanced Top",
        "",
        markdown_table(
            latest[latest["p35_list"] == "board_balanced"].sort_values(["horizon", "portfolio_rank"]),
            [
                "horizon",
                "portfolio_rank",
                "symbol",
                "name",
                "board_group",
                "entry_close",
                "score",
                "horizon_rank",
                "due_date",
                "status",
            ],
            30,
        ),
        "",
        "## Files",
        "",
        f"- signal ledger: `{signal_path.relative_to(PROJECT_ROOT)}`",
        f"- portfolio ledger: `{portfolio_path.relative_to(PROJECT_ROOT)}`",
    ]
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    candidates_path = Path(args.candidates)
    signal_path = Path(args.signal_ledger)
    portfolio_path = Path(args.portfolio_ledger)
    report_path = Path(args.report)

    candidates = normalize_candidates(candidates_path)
    new_signals = build_signal_rows(candidates, args.horizons)
    new_portfolio = build_portfolio_rows(new_signals, args.top_k)

    signal_key = ["as_of_date", "model", "p35_list", "horizon", "symbol"]
    portfolio_key = ["as_of_date", "model", "strategy", "horizon", "symbol"]
    signals = upsert(read_existing(signal_path), new_signals, signal_key, args.replace_date)
    portfolio = upsert(read_existing(portfolio_path), new_portfolio, portfolio_key, args.replace_date)

    stable_write(signals, signal_path, ["as_of_date", "p35_list", "horizon", "p35_list_rank", "symbol"])
    stable_write(portfolio, portfolio_path, ["as_of_date", "strategy", "horizon", "portfolio_rank", "symbol"])
    write_report(signals, portfolio, signal_path, portfolio_path, report_path, args.top_k)

    print(f"Signals: {len(new_signals)} new, {len(signals)} total -> {signal_path}")
    print(f"Portfolio: {len(new_portfolio)} new, {len(portfolio)} total -> {portfolio_path}")
    print(f"Report: {report_path}")
    print("\nLatest portfolio preview:")
    print(
        new_portfolio[
            ["p35_list", "horizon", "portfolio_rank", "symbol", "name", "board_group", "entry_close", "due_date", "status"]
        ]
        .head(30)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
