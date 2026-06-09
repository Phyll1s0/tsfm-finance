from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCORES = PROJECT_ROOT / "results" / "scores"
LEDGER_DIR = PROJECT_ROOT / "results" / "paper_trading"
METRICS = PROJECT_ROOT / "results" / "metrics"

DEFAULT_SCORES = SCORES / "p26b_latest_personal_watchlist_scores.csv"
DEFAULT_SIGNALS = LEDGER_DIR / "p28_p26b_signal_ledger.csv"
DEFAULT_PORTFOLIO = LEDGER_DIR / "p28_p26b_portfolio_ledger.csv"
DEFAULT_REPORT = METRICS / "p28_paper_trading_ledger_report.md"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Append or refresh a no-label P26b paper-trading ledger. "
            "Signals are saved before future returns are known."
        )
    )
    parser.add_argument("--scores", default=str(DEFAULT_SCORES))
    parser.add_argument("--signal-ledger", default=str(DEFAULT_SIGNALS))
    parser.add_argument("--portfolio-ledger", default=str(DEFAULT_PORTFOLIO))
    parser.add_argument("--report", default=str(DEFAULT_REPORT))
    parser.add_argument("--horizon", type=int, default=20)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--strategy", default="p26b_h20_long_only_top5")
    parser.add_argument(
        "--replace-date",
        action="store_true",
        help="Replace existing rows for the same as_of_date/model/horizon/strategy.",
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


def build_signal_rows(scores: pd.DataFrame, horizon: int, strategy: str) -> pd.DataFrame:
    as_of = pd.Timestamp(scores["date"].iloc[0])
    due = target_due_date(as_of, horizon)
    score_col = "p26b_latest_score"
    horizon_rank_col = f"rank_h{horizon}"
    horizon_percentile_col = f"percentile_h{horizon}"
    rows = scores.copy()
    rows["as_of_date"] = as_of.date().isoformat()
    rows["due_date"] = due.date().isoformat()
    rows["model"] = "P26b cost-aware deployment student"
    rows["strategy"] = strategy
    rows["horizon"] = int(horizon)
    rows["selected"] = False
    rows["position_weight"] = 0.0
    rows["score"] = rows[score_col]
    rows["overall_rank"] = rows["p26b_latest_rank"]
    rows["horizon_rank"] = rows[horizon_rank_col]
    rows["horizon_percentile"] = rows[horizon_percentile_col]
    rows["entry_close"] = rows["close"]
    rows["entry_volume"] = rows["volume"]
    keep = [
        "as_of_date",
        "due_date",
        "model",
        "strategy",
        "horizon",
        "symbol",
        "name",
        "asset_type",
        "theme",
        "theme_bucket",
        "entry_close",
        "entry_volume",
        "score",
        "overall_rank",
        "horizon_rank",
        "horizon_percentile",
        "rank_h5",
        "rank_h20",
        "rank_h30",
        "selected",
        "position_weight",
    ]
    missing = [col for col in keep if col not in rows.columns]
    if missing:
        raise ValueError(f"Scores are missing columns: {missing}")
    return rows[keep]


def build_portfolio_rows(signals: pd.DataFrame, top_k: int) -> pd.DataFrame:
    selected = signals.sort_values(["horizon_rank", "overall_rank", "symbol"], ascending=[True, True, True]).head(top_k).copy()
    selected["selected"] = True
    selected["position_weight"] = 1.0 / len(selected) if len(selected) else np.nan
    selected["portfolio_leg"] = "long"
    selected["portfolio_rank"] = np.arange(1, len(selected) + 1)
    selected["status"] = "pending_label"
    selected["exit_close"] = np.nan
    selected["realized_return"] = np.nan
    selected["net_realized_return_10bps"] = np.nan
    return selected[
        [
            "as_of_date",
            "due_date",
            "model",
            "strategy",
            "horizon",
            "portfolio_rank",
            "portfolio_leg",
            "symbol",
            "name",
            "asset_type",
            "theme",
            "theme_bucket",
            "entry_close",
            "entry_volume",
            "score",
            "overall_rank",
            "horizon_rank",
            "horizon_percentile",
            "rank_h5",
            "rank_h20",
            "rank_h30",
            "position_weight",
            "status",
            "exit_close",
            "realized_return",
            "net_realized_return_10bps",
        ]
    ]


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


def markdown_table(frame: pd.DataFrame, columns: list[str], max_rows: int = 20) -> str:
    data = frame[columns].head(max_rows).copy()
    if data.empty:
        return "(empty)"
    lines = ["|" + "|".join(columns) + "|", "|" + "|".join(["---"] * len(columns)) + "|"]
    for _, row in data.iterrows():
        cells = []
        for col in columns:
            value = row[col]
            if isinstance(value, (float, np.floating)):
                cells.append(f"{float(value):.6g}")
            else:
                cells.append(str(value))
        lines.append("|" + "|".join(cells) + "|")
    return "\n".join(lines)


def write_report(signals: pd.DataFrame, portfolio: pd.DataFrame, signal_path: Path, portfolio_path: Path, report_path: Path) -> None:
    latest_date = str(signals["as_of_date"].max())
    latest_port = portfolio[portfolio["as_of_date"] == latest_date].copy()
    lines = [
        "# P28 Paper-trading Ledger",
        "",
        f"latest_as_of_date: `{latest_date}`",
        "",
        "This ledger records predictions before labels are known. It is a research paper-trading log, not investment advice and not a real-money order sheet.",
        "",
        "## Latest Portfolio",
        "",
        markdown_table(
            latest_port,
            [
                "portfolio_rank",
                "symbol",
                "name",
                "asset_type",
                "theme",
                "entry_close",
                "score",
                "horizon_rank",
                "position_weight",
                "due_date",
                "status",
            ],
            max_rows=20,
        ),
        "",
        "## Ledger Status",
        "",
        f"- signal rows: `{len(signals)}`",
        f"- portfolio rows: `{len(portfolio)}`",
        f"- pending labels: `{int((portfolio['status'] == 'pending_label').sum())}`",
        f"- labeled rows: `{int((portfolio['status'] == 'labeled').sum())}`",
        "",
        f"Signal ledger: `{signal_path.relative_to(PROJECT_ROOT)}`",
        f"Portfolio ledger: `{portfolio_path.relative_to(PROJECT_ROOT)}`",
    ]
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    scores_path = Path(args.scores)
    signal_path = Path(args.signal_ledger)
    portfolio_path = Path(args.portfolio_ledger)
    report_path = Path(args.report)

    scores = pd.read_csv(scores_path)
    if scores.empty:
        raise SystemExit("Scores file is empty.")
    scores["date"] = pd.to_datetime(scores["date"])
    as_of_dates = scores["date"].dt.date.astype(str).unique()
    if len(as_of_dates) != 1:
        raise ValueError(f"Scores must contain one as_of date, got: {as_of_dates}")

    new_signals = build_signal_rows(scores, args.horizon, args.strategy)
    new_portfolio = build_portfolio_rows(new_signals, args.top_k)

    signal_existing = read_existing(signal_path)
    portfolio_existing = read_existing(portfolio_path)
    signal_key = ["as_of_date", "model", "strategy", "horizon", "symbol"]
    portfolio_key = ["as_of_date", "model", "strategy", "horizon", "symbol"]
    signals = upsert(signal_existing, new_signals, signal_key, replace=args.replace_date)
    portfolio = upsert(portfolio_existing, new_portfolio, portfolio_key, replace=args.replace_date)

    stable_write(signals, signal_path, ["as_of_date", "strategy", "horizon", "horizon_rank", "symbol"])
    stable_write(portfolio, portfolio_path, ["as_of_date", "strategy", "horizon", "portfolio_rank", "symbol"])
    write_report(signals, portfolio, signal_path, portfolio_path, report_path)

    print(f"Appended/updated as_of_date: {new_signals['as_of_date'].iloc[0]}")
    print(f"Signals: {len(new_signals)} new, {len(signals)} total -> {signal_path}")
    print(f"Portfolio: {len(new_portfolio)} new, {len(portfolio)} total -> {portfolio_path}")
    print(f"Report: {report_path}")
    print("\nLatest portfolio:")
    print(
        new_portfolio[
            [
                "portfolio_rank",
                "symbol",
                "name",
                "asset_type",
                "theme",
                "entry_close",
                "score",
                "horizon_rank",
                "position_weight",
                "due_date",
                "status",
            ]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
