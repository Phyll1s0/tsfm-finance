from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
LEDGER_DIR = PROJECT_ROOT / "results" / "paper_trading"
METRICS = PROJECT_ROOT / "results" / "metrics"

DEFAULT_DATA = PROJECT_ROOT / "data" / "processed" / "yfinance_personal_watchlist_daily_ohlcv_latest.csv"
DEFAULT_PORTFOLIO = LEDGER_DIR / "p28_p26b_portfolio_ledger.csv"
DEFAULT_EVALUATED = LEDGER_DIR / "p28_p26b_portfolio_ledger_evaluated.csv"
DEFAULT_SUMMARY = METRICS / "p28_paper_trading_evaluation_summary.csv"
DEFAULT_REPORT = METRICS / "p28_paper_trading_evaluation_report.md"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate due P28 paper-trading ledger rows.")
    parser.add_argument("--data", default=str(DEFAULT_DATA))
    parser.add_argument("--portfolio-ledger", default=str(DEFAULT_PORTFOLIO))
    parser.add_argument("--evaluated-output", default=str(DEFAULT_EVALUATED))
    parser.add_argument("--summary-output", default=str(DEFAULT_SUMMARY))
    parser.add_argument("--report", default=str(DEFAULT_REPORT))
    parser.add_argument("--cost-bps", type=float, default=10.0)
    return parser.parse_args()


def stable_write(frame: pd.DataFrame, path: Path, sort_cols: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    cols = [col for col in sort_cols if col in frame.columns]
    out = frame.sort_values(cols).reset_index(drop=True) if cols else frame.copy()
    out.to_csv(path, index=False, float_format="%.12g")


def load_prices(path: Path) -> pd.DataFrame:
    data = pd.read_csv(path)
    data["date"] = pd.to_datetime(data["date"])
    data["close"] = pd.to_numeric(data["close"], errors="coerce")
    return data.dropna(subset=["symbol", "date", "close"]).copy()


def evaluate_rows(portfolio: pd.DataFrame, prices: pd.DataFrame, cost_bps: float) -> pd.DataFrame:
    out = portfolio.copy()
    out["as_of_date"] = pd.to_datetime(out["as_of_date"])
    out["due_date"] = pd.to_datetime(out["due_date"])
    latest_price_date = pd.Timestamp(prices["date"].max())
    price_lookup = prices.set_index(["symbol", "date"])["close"]
    exit_closes = []
    statuses = []
    realized = []
    net_realized = []
    for _, row in out.iterrows():
        due = pd.Timestamp(row["due_date"])
        symbol = row["symbol"]
        entry_close = float(row["entry_close"])
        if due > latest_price_date:
            exit_closes.append(np.nan)
            statuses.append("pending_label")
            realized.append(np.nan)
            net_realized.append(np.nan)
            continue
        close = price_lookup.get((symbol, due), np.nan)
        if pd.isna(close):
            symbol_prices = prices[(prices["symbol"] == symbol) & (prices["date"] >= due)].sort_values("date")
            close = float(symbol_prices["close"].iloc[0]) if not symbol_prices.empty else np.nan
        if pd.isna(close):
            exit_closes.append(np.nan)
            statuses.append("missing_exit_price")
            realized.append(np.nan)
            net_realized.append(np.nan)
            continue
        ret = float(np.log(max(float(close), 1e-12) / max(entry_close, 1e-12)))
        exit_closes.append(float(close))
        statuses.append("labeled")
        realized.append(ret)
        net_realized.append(ret - float(cost_bps) / 10000.0)
    out["exit_close"] = exit_closes
    out["status"] = statuses
    out["realized_return"] = realized
    out[f"net_realized_return_{int(cost_bps)}bps"] = net_realized
    out["as_of_date"] = out["as_of_date"].dt.date.astype(str)
    out["due_date"] = out["due_date"].dt.date.astype(str)
    return out


def summarize(evaluated: pd.DataFrame, cost_bps: float) -> pd.DataFrame:
    labeled = evaluated[evaluated["status"] == "labeled"].copy()
    if labeled.empty:
        return pd.DataFrame(
            columns=[
                "as_of_date",
                "due_date",
                "strategy",
                "horizon",
                "position_count",
                "portfolio_return",
                "portfolio_net_return",
                "hit_rate",
                "best_symbol",
                "worst_symbol",
            ]
        )
    net_col = f"net_realized_return_{int(cost_bps)}bps"
    rows = []
    for keys, group in labeled.groupby(["as_of_date", "due_date", "strategy", "horizon"], sort=True):
        as_of, due, strategy, horizon = keys
        weighted = group["position_weight"].astype(float)
        gross = float((group["realized_return"].astype(float) * weighted).sum())
        net = float((group[net_col].astype(float) * weighted).sum())
        best = group.sort_values("realized_return", ascending=False).iloc[0]
        worst = group.sort_values("realized_return", ascending=True).iloc[0]
        rows.append(
            {
                "as_of_date": as_of,
                "due_date": due,
                "strategy": strategy,
                "horizon": int(horizon),
                "position_count": int(len(group)),
                "portfolio_return": gross,
                "portfolio_net_return": net,
                "hit_rate": float((group["realized_return"] > 0).mean()),
                "best_symbol": best["symbol"],
                "worst_symbol": worst["symbol"],
            }
        )
    return pd.DataFrame(rows)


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


def write_report(evaluated: pd.DataFrame, summary: pd.DataFrame, report: Path, cost_bps: float) -> None:
    pending = evaluated[evaluated["status"] == "pending_label"].copy()
    labeled = evaluated[evaluated["status"] == "labeled"].copy()
    latest_pending = pending.sort_values(["as_of_date", "portfolio_rank"]).tail(20)
    lines = [
        "# P28 Paper-trading Evaluation",
        "",
        f"cost_bps: `{cost_bps}`",
        "",
        "Rows are labeled only after the due date exists in OHLCV. Pending rows are not evaluated yet.",
        "",
        "## Summary",
        "",
        markdown_table(
            summary,
            [
                "as_of_date",
                "due_date",
                "strategy",
                "horizon",
                "position_count",
                "portfolio_return",
                "portfolio_net_return",
                "hit_rate",
                "best_symbol",
                "worst_symbol",
            ],
            max_rows=30,
        ),
        "",
        "## Pending Rows",
        "",
        markdown_table(
            latest_pending,
            ["as_of_date", "due_date", "portfolio_rank", "symbol", "name", "entry_close", "score", "status"],
            max_rows=20,
        ),
        "",
        "## Counts",
        "",
        f"- labeled rows: `{len(labeled)}`",
        f"- pending rows: `{len(pending)}`",
        f"- missing exit price rows: `{int((evaluated['status'] == 'missing_exit_price').sum())}`",
    ]
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    portfolio_path = Path(args.portfolio_ledger)
    if not portfolio_path.exists():
        raise SystemExit(f"No portfolio ledger found: {portfolio_path}")
    portfolio = pd.read_csv(portfolio_path)
    prices = load_prices(Path(args.data))
    evaluated = evaluate_rows(portfolio, prices, args.cost_bps)
    summary = summarize(evaluated, args.cost_bps)

    evaluated_path = Path(args.evaluated_output)
    summary_path = Path(args.summary_output)
    report_path = Path(args.report)
    stable_write(evaluated, evaluated_path, ["as_of_date", "strategy", "horizon", "portfolio_rank", "symbol"])
    stable_write(summary, summary_path, ["as_of_date", "strategy", "horizon"])
    write_report(evaluated, summary, report_path, args.cost_bps)

    print(f"Evaluated ledger: {evaluated_path}")
    print(f"Summary: {summary_path}")
    print(f"Report: {report_path}")
    print(f"Labeled rows: {(evaluated['status'] == 'labeled').sum()}")
    print(f"Pending rows: {(evaluated['status'] == 'pending_label').sum()}")
    if not summary.empty:
        print("\nSummary:")
        print(summary.to_string(index=False))
    else:
        print("\nNo due rows yet.")


if __name__ == "__main__":
    main()
