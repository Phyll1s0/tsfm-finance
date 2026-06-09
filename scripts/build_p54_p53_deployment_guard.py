from __future__ import annotations

import argparse
import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(PROJECT_ROOT / ".cache" / "matplotlib"))

import numpy as np
import pandas as pd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build a risk-aware deployment candidate list from P53 latest TSFM scores."
    )
    parser.add_argument(
        "--scores",
        default=str(PROJECT_ROOT / "results" / "scores" / "p53_latest_rank_ensemble_20260603_scores.csv"),
    )
    parser.add_argument(
        "--ohlcv",
        default=str(PROJECT_ROOT / "data" / "processed" / "baostock_all_a_daily_ohlcv.csv"),
    )
    parser.add_argument("--as-of-date", default=None)
    parser.add_argument("--top-k", type=int, default=30)
    parser.add_argument("--board-cap", type=int, default=5)
    parser.add_argument("--min-amount", type=float, default=50_000_000.0)
    parser.add_argument("--min-close", type=float, default=5.0)
    parser.add_argument("--max-20d-runup", type=float, default=0.45)
    parser.add_argument("--max-20d-drawdown", type=float, default=-0.35)
    parser.add_argument("--output-prefix", default="p54_p53_deployment_guard_20260603")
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


def rank_pct(series: pd.Series, ascending: bool = True) -> pd.Series:
    return series.rank(method="average", pct=True, ascending=ascending)


def load_scores(path: Path) -> pd.DataFrame:
    scores = pd.read_csv(path)
    required = {
        "symbol",
        "date",
        "close",
        "amount_proxy",
        "board_group",
        "name",
        "p53_tradable",
        "p53_research_score",
        "p53_percentile_h5",
        "p53_percentile_h20",
        "p53_percentile_h30",
    }
    missing = sorted(required - set(scores.columns))
    if missing:
        raise ValueError(f"Missing required score columns: {missing}")
    scores["date"] = pd.to_datetime(scores["date"])
    return scores


def add_recent_ohlcv_features(scores: pd.DataFrame, ohlcv_path: Path, as_of_date: str | None) -> pd.DataFrame:
    latest_date = pd.Timestamp(as_of_date) if as_of_date else pd.Timestamp(scores["date"].max())
    symbols = set(scores["symbol"].astype(str))
    usecols = ["symbol", "date", "open", "high", "low", "close", "volume", "amount"]
    raw = pd.read_csv(ohlcv_path, usecols=usecols, parse_dates=["date"])
    raw = raw[raw["symbol"].astype(str).isin(symbols)]
    raw = raw[raw["date"] <= latest_date].sort_values(["symbol", "date"]).copy()

    feature_rows: list[dict[str, object]] = []
    for symbol, group in raw.groupby("symbol", sort=False):
        tail = group.tail(90).copy()
        if tail.empty:
            continue
        closes = tail["close"].astype(float)
        latest = tail.iloc[-1]
        returns = closes.pct_change()
        close_latest = float(latest["close"])

        def window_return(days: int) -> float:
            if len(closes) <= days:
                return np.nan
            prev = float(closes.iloc[-days - 1])
            return close_latest / prev - 1.0 if prev > 0 else np.nan

        ret_5 = window_return(5)
        ret_20 = window_return(20)
        ret_60 = window_return(60)
        vol_20 = float(returns.tail(20).std(ddof=0)) if returns.tail(20).notna().sum() >= 5 else np.nan
        avg_amount_20 = float(tail["amount"].tail(20).mean())
        max_close_20 = float(closes.tail(20).max())
        drawdown_20 = close_latest / max_close_20 - 1.0 if max_close_20 > 0 else np.nan
        range_pct_5 = float(((tail["high"] - tail["low"]) / tail["close"].replace(0, np.nan)).tail(5).mean())
        feature_rows.append(
            {
                "symbol": str(symbol),
                "latest_ohlcv_date": pd.Timestamp(latest["date"]),
                "ret_5d": ret_5,
                "ret_20d": ret_20,
                "ret_60d": ret_60,
                "vol_20d": vol_20,
                "avg_amount_20d": avg_amount_20,
                "drawdown_20d": drawdown_20,
                "range_pct_5d": range_pct_5,
            }
        )

    features = pd.DataFrame(feature_rows)
    out = scores.merge(features, on="symbol", how="left")
    out["amount_consistent"] = np.maximum(out["amount_proxy"].astype(float), out["avg_amount_20d"].fillna(0.0))
    return out


def add_guard_scores(frame: pd.DataFrame, args: argparse.Namespace) -> pd.DataFrame:
    out = frame.copy()

    h_cols = ["p53_percentile_h5", "p53_percentile_h20", "p53_percentile_h30"]
    out["p54_horizon_consistency"] = out[h_cols].min(axis=1)
    out["p54_h20_h30_consensus"] = 0.5 * out["p53_percentile_h20"] + 0.5 * out["p53_percentile_h30"]
    out["p54_short_term_support"] = out["p53_percentile_h5"]

    out["liquidity_pct"] = out.groupby("date", sort=False)["amount_consistent"].transform(rank_pct)
    out["volatility_pct"] = out.groupby("date", sort=False)["vol_20d"].transform(lambda s: rank_pct(s, ascending=True))
    out["runup_pct"] = out.groupby("date", sort=False)["ret_20d"].transform(lambda s: rank_pct(s, ascending=True))
    out["drawdown_pct"] = out.groupby("date", sort=False)["drawdown_20d"].transform(lambda s: rank_pct(s, ascending=False))

    risk_flags: list[str] = []
    for _, row in out.iterrows():
        flags: list[str] = []
        existing = "" if pd.isna(row.get("p53_exclusion_reason")) else str(row.get("p53_exclusion_reason"))
        if existing:
            flags.extend([flag for flag in existing.split(";") if flag])
        if float(row.get("close", np.nan)) < args.min_close:
            flags.append("p54_low_price")
        if float(row.get("amount_consistent", 0.0)) < args.min_amount:
            flags.append("p54_low_liquidity")
        if pd.notna(row.get("ret_20d")) and float(row["ret_20d"]) > args.max_20d_runup:
            flags.append("recent_runup_too_hot")
        if pd.notna(row.get("drawdown_20d")) and float(row["drawdown_20d"]) < args.max_20d_drawdown:
            flags.append("recent_drawdown_too_deep")
        if pd.notna(row.get("volatility_pct")) and float(row["volatility_pct"]) > 0.95:
            flags.append("extreme_volatility")
        risk_flags.append(";".join(dict.fromkeys(flags)))

    out["p54_risk_flags"] = risk_flags
    out["p54_guard_pass"] = out["p54_risk_flags"].eq("")

    liquidity_bonus = out["liquidity_pct"].fillna(0.5).clip(0, 1)
    vol_penalty = (out["volatility_pct"].fillna(0.5) - 0.5).clip(lower=0) * 0.10
    runup_penalty = (out["runup_pct"].fillna(0.5) - 0.80).clip(lower=0) * 0.12
    drawdown_penalty = (1.0 - out["drawdown_pct"].fillna(0.5)).clip(lower=0) * 0.08
    flag_penalty = np.where(out["p54_guard_pass"], 0.0, 0.15)

    out["p54_deployment_score"] = (
        0.62 * out["p53_research_score"].astype(float)
        + 0.20 * out["p54_h20_h30_consensus"].astype(float)
        + 0.10 * out["p54_horizon_consistency"].astype(float)
        + 0.08 * liquidity_bonus
        - vol_penalty
        - runup_penalty
        - drawdown_penalty
        - flag_penalty
    )
    out["p54_deployment_score"] = out["p54_deployment_score"].clip(-1, 1)
    out["p54_research_rank"] = out["p53_research_score"].rank(ascending=False, method="min").astype(int)
    out["p54_deployment_rank"] = out["p54_deployment_score"].rank(ascending=False, method="min").astype(int)
    return out.sort_values(["p54_deployment_rank", "symbol"]).reset_index(drop=True)


def board_balanced(frame: pd.DataFrame, top_k: int, board_cap: int) -> pd.DataFrame:
    candidates = frame[frame["p54_guard_pass"]].sort_values(["p54_deployment_rank", "symbol"]).copy()
    rows: list[pd.Series] = []
    counts: dict[str, int] = {}
    for _, row in candidates.iterrows():
        board = str(row["board_group"])
        if counts.get(board, 0) >= board_cap:
            continue
        rows.append(row)
        counts[board] = counts.get(board, 0) + 1
        if len(rows) >= top_k:
            break
    if not rows:
        return candidates.head(0).copy()
    out = pd.DataFrame(rows).reset_index(drop=True)
    out["p54_board_balanced_rank"] = np.arange(1, len(out) + 1)
    return out


def explain_candidate(row: pd.Series) -> str:
    strengths: list[str] = []
    if float(row["p53_percentile_h20"]) >= 0.95 and float(row["p53_percentile_h30"]) >= 0.90:
        strengths.append("h20/h30 strong")
    elif float(row["p53_percentile_h20"]) >= 0.95:
        strengths.append("h20 strong")
    elif float(row["p53_percentile_h30"]) >= 0.95:
        strengths.append("h30 strong")
    if float(row.get("p53_percentile_h5", 0.0)) >= 0.90:
        strengths.append("h5 support")
    if float(row.get("liquidity_pct", 0.0)) >= 0.70:
        strengths.append("liquid")
    if pd.notna(row.get("ret_20d")) and -0.15 <= float(row["ret_20d"]) <= 0.25:
        strengths.append("not overheated")
    if not strengths:
        strengths.append("TSFM rank signal")
    return "; ".join(strengths)


def write_outputs(scored: pd.DataFrame, args: argparse.Namespace) -> None:
    metrics_dir = PROJECT_ROOT / "results" / "metrics"
    scores_dir = PROJECT_ROOT / "results" / "scores"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    scores_dir.mkdir(parents=True, exist_ok=True)

    scored = scored.copy()
    scored["p54_explanation"] = scored.apply(explain_candidate, axis=1)
    guarded = scored[scored["p54_guard_pass"]].sort_values(["p54_deployment_rank", "symbol"]).head(args.top_k).copy()
    balanced = board_balanced(scored, args.top_k, args.board_cap)
    all_path = scores_dir / f"{args.output_prefix}_scores.csv"
    top_path = scores_dir / f"{args.output_prefix}_top_candidates.csv"
    scored.to_csv(all_path, index=False)
    guarded.to_csv(top_path, index=False)

    top_cols = [
        "p54_deployment_rank",
        "p54_research_rank",
        "p54_board_balanced_rank",
        "symbol",
        "name",
        "board_group",
        "date",
        "close",
        "p54_deployment_score",
        "p53_research_score",
        "p53_percentile_h5",
        "p53_percentile_h20",
        "p53_percentile_h30",
        "ret_5d",
        "ret_20d",
        "vol_20d",
        "drawdown_20d",
        "avg_amount_20d",
        "p54_explanation",
        "p54_risk_flags",
    ]
    top_cols = [col for col in top_cols if col in scored.columns]
    latest_date = str(scored["date"].max().date())
    pass_count = int(scored["p54_guard_pass"].sum())
    flag_counts = (
        scored.loc[~scored["p54_guard_pass"], "p54_risk_flags"]
        .str.split(";")
        .explode()
        .replace("", np.nan)
        .dropna()
        .value_counts()
        .reset_index()
    )
    flag_counts.columns = ["risk_flag", "count"] if not flag_counts.empty else ["risk_flag", "count"]

    report = [
        "# P54 P53 Deployment Guard",
        "",
        "This report keeps P53 as the TSFM alpha model and adds a separate deployment guard for tradability, recent risk, and explanation.",
        "",
        f"- as_of_date: `{latest_date}`",
        f"- input_scores: `{args.scores}`",
        f"- scored_rows: `{len(scored)}`",
        f"- guard_pass_rows: `{pass_count}`",
        f"- output_scores: `{all_path}`",
        f"- output_top_candidates: `{top_path}`",
        "",
        "## Scoring Logic",
        "",
        "`p54_deployment_score = P53 research score + h20/h30 consensus + horizon consistency + liquidity bonus - volatility/runup/drawdown/flag penalties`.",
        "",
        "This is not a new predictive backbone. It is a deployment calibration layer on top of the P53 TSFM rank ensemble.",
        "",
        "## Top Guarded Candidates",
        "",
        markdown_table(guarded, top_cols, args.top_k),
        "",
        "## Board-balanced Guarded Candidates",
        "",
        markdown_table(balanced, top_cols, args.top_k),
        "",
        "## Risk Flag Counts",
        "",
        markdown_table(flag_counts, ["risk_flag", "count"]) if not flag_counts.empty else "_No risk flags._",
        "",
        "## Interpretation",
        "",
        "- P53 is still the research alpha source; P54 only changes deployment ordering.",
        "- h1 is still excluded because the P53.15 trading audit found h1 cost-after behavior weak.",
        "- Candidates with recent extreme drawdown, low liquidity, low price, ST-like names, or overheated 20-day run-up are penalized or excluded from the guarded list.",
        "",
    ]
    (metrics_dir / f"{args.output_prefix}_report.md").write_text("\n".join(report), encoding="utf-8")


def main() -> None:
    args = parse_args()
    scores = load_scores(Path(args.scores))
    enriched = add_recent_ohlcv_features(scores, Path(args.ohlcv), args.as_of_date)
    guarded = add_guard_scores(enriched, args)
    write_outputs(guarded, args)
    print(f"scored={len(guarded)} guard_pass={int(guarded['p54_guard_pass'].sum())}")
    print(f"latest_date={guarded['date'].max().date()}")
    print(
        guarded[guarded["p54_guard_pass"]]
        .sort_values(["p54_deployment_rank", "symbol"])[
            [
                "p54_deployment_rank",
                "p54_research_rank",
                "symbol",
                "name",
                "board_group",
                "close",
                "p54_deployment_score",
                "p53_research_score",
                "p53_percentile_h20",
                "p53_percentile_h30",
                "ret_20d",
                "vol_20d",
                "drawdown_20d",
                "avg_amount_20d",
                "p54_risk_flags",
            ]
        ]
        .head(args.top_k)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
