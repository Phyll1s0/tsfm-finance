from __future__ import annotations

import argparse
import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(PROJECT_ROOT / ".cache" / "matplotlib"))

import numpy as np
import pandas as pd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create or append a P54 paper-trading ledger.")
    parser.add_argument(
        "--all-scores",
        default=str(PROJECT_ROOT / "results" / "scores" / "p54_p53_deployment_guard_all_20260603_scores.csv"),
    )
    parser.add_argument(
        "--watchlist-scores",
        default=str(PROJECT_ROOT / "results" / "scores" / "p54_user_watchlist_20260603_covered_scores.csv"),
    )
    parser.add_argument("--signal-date", default="2026-06-03")
    parser.add_argument("--horizons", type=int, nargs="+", default=[5, 20, 30])
    parser.add_argument("--top-k", type=int, default=30)
    parser.add_argument("--watchlist-top-k", type=int, default=13)
    parser.add_argument("--ledger", default=str(PROJECT_ROOT / "results" / "scores" / "p54_paper_trading_ledger.csv"))
    parser.add_argument("--report", default=str(PROJECT_ROOT / "results" / "metrics" / "p54_paper_trading_ledger_report.md"))
    return parser.parse_args()


def fmt(value: object, digits: int = 6) -> str:
    if value is None or pd.isna(value):
        return "nan"
    if isinstance(value, (float, np.floating)):
        return f"{float(value):.{digits}g}"
    return str(value)


def markdown_table(frame: pd.DataFrame, columns: list[str], max_rows: int | None = None) -> str:
    if frame.empty:
        return "_No rows._"
    data = frame[columns].head(max_rows).copy() if max_rows else frame[columns].copy()
    lines = ["|" + "|".join(columns) + "|", "|" + "|".join(["---"] * len(columns)) + "|"]
    for _, row in data.iterrows():
        lines.append("|" + "|".join(fmt(row[col]) for col in columns) + "|")
    return "\n".join(lines)


def target_due_date(signal_date: str, horizon: int) -> str:
    return str((pd.Timestamp(signal_date) + pd.offsets.BDay(int(horizon))).date())


def build_rows(frame: pd.DataFrame, portfolio_name: str, rank_col: str, top_k: int, signal_date: str, horizons: list[int]) -> pd.DataFrame:
    clean = frame.copy()
    clean = clean[clean["p54_guard_pass"].astype(bool)].copy()
    clean = clean.sort_values([rank_col, "symbol"], ascending=[True, True]).head(top_k)
    rows: list[dict[str, object]] = []
    for _, row in clean.iterrows():
        for horizon in horizons:
            rows.append(
                {
                    "model_id": "P54_P53_TFSM_deployment_guard",
                    "portfolio_name": portfolio_name,
                    "signal_date": signal_date,
                    "horizon": int(horizon),
                    "due_date": target_due_date(signal_date, int(horizon)),
                    "symbol": row["symbol"],
                    "name": row.get("name", ""),
                    "rank": int(row[rank_col]) if pd.notna(row[rank_col]) else np.nan,
                    "p54_deployment_score": float(row["p54_deployment_score"]),
                    "p53_research_score": float(row["p53_research_score"]),
                    "p54_deployment_rank": int(row["p54_deployment_rank"]) if pd.notna(row.get("p54_deployment_rank")) else np.nan,
                    "p54_research_rank": int(row["p54_research_rank"]) if pd.notna(row.get("p54_research_rank")) else np.nan,
                    "p53_percentile_h5": float(row.get("p53_percentile_h5", np.nan)),
                    "p53_percentile_h20": float(row.get("p53_percentile_h20", np.nan)),
                    "p53_percentile_h30": float(row.get("p53_percentile_h30", np.nan)),
                    "close_at_signal": float(row.get("close", np.nan)),
                    "ret_20d_at_signal": float(row.get("ret_20d", np.nan)),
                    "vol_20d_at_signal": float(row.get("vol_20d", np.nan)),
                    "drawdown_20d_at_signal": float(row.get("drawdown_20d", np.nan)),
                    "avg_amount_20d_at_signal": float(row.get("avg_amount_20d", np.nan)),
                    "risk_flags_at_signal": "" if pd.isna(row.get("p54_risk_flags", "")) else row.get("p54_risk_flags", ""),
                    "label_status": "pending",
                    "realized_return": np.nan,
                    "realized_close": np.nan,
                    "backfill_date": "",
                }
            )
    return pd.DataFrame(rows)


def main() -> None:
    args = parse_args()
    all_scores = pd.read_csv(args.all_scores)
    watchlist_scores = pd.read_csv(args.watchlist_scores)
    horizons = [int(h) for h in args.horizons]

    all_rows = build_rows(all_scores, "p54_all_eligible_top30", "p54_deployment_rank", args.top_k, args.signal_date, horizons)
    watchlist_rows = build_rows(
        watchlist_scores,
        "p54_user_watchlist_guarded",
        "p54_watchlist_guarded_rank",
        args.watchlist_top_k,
        args.signal_date,
        horizons,
    )
    new_rows = pd.concat([all_rows, watchlist_rows], ignore_index=True)

    ledger_path = Path(args.ledger)
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    if ledger_path.exists():
        old = pd.read_csv(ledger_path)
        key_cols = ["model_id", "portfolio_name", "signal_date", "horizon", "symbol"]
        old_keys = set(map(tuple, old[key_cols].astype(str).to_numpy()))
        mask = [tuple(map(str, row)) not in old_keys for row in new_rows[key_cols].to_numpy()]
        ledger = pd.concat([old, new_rows.loc[mask]], ignore_index=True)
    else:
        ledger = new_rows
    ledger.to_csv(ledger_path, index=False)

    summary = (
        ledger[ledger["signal_date"].astype(str).eq(args.signal_date)]
        .groupby(["portfolio_name", "horizon"], dropna=False)
        .agg(signal_count=("symbol", "count"), due_date=("due_date", "first"), pending=("label_status", lambda s: int((s == "pending").sum())))
        .reset_index()
    )
    top_preview = new_rows[new_rows["horizon"].eq(horizons[0])].copy()
    report_path = Path(args.report)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# P54 Paper Trading Ledger",
        "",
        "This ledger freezes P54 candidates for later realized-return backfill. It is a research ledger, not trading advice.",
        "",
        f"- signal_date: `{args.signal_date}`",
        f"- horizons: `{horizons}`",
        f"- ledger: `{ledger_path}`",
        f"- new_rows: `{len(new_rows)}`",
        f"- total_rows: `{len(ledger)}`",
        "",
        "## Signal Summary",
        "",
        markdown_table(summary, ["portfolio_name", "horizon", "signal_count", "due_date", "pending"]),
        "",
        "## h5 Preview",
        "",
        markdown_table(
            top_preview,
            [
                "portfolio_name",
                "rank",
                "symbol",
                "name",
                "p54_deployment_score",
                "p53_research_score",
                "due_date",
                "label_status",
            ],
            60,
        ),
        "",
        "## Backfill Rule",
        "",
        "- h5 can be backfilled after the 5th trading day following the signal date.",
        "- h20/h30 should wait for their due dates. Do not edit original scores after the fact.",
        "",
    ]
    report_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"new_rows={len(new_rows)} total_rows={len(ledger)} ledger={ledger_path}")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
