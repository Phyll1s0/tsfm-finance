from __future__ import annotations

import argparse
import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(PROJECT_ROOT / ".cache" / "matplotlib"))

import numpy as np
import pandas as pd


DEFAULT_WATCHLIST_CODES = [
    "600729",
    "600727",
    "002042",
    "603297",
    "600029",
    "562660",
    "601728",
    "000788",
    "001258",
    "512400",
    "513330",
    "000002",
    "588760",
    "516020",
    "560860",
    "886044",
    "512170",
    "510300",
    "588000",
    "159929",
    "000100",
    "000725",
    "159527",
    "000062",
    "159300",
    "560090",
    "513060",
    "562010",
    "516800",
    "159273",
    "159227",
    "000620",
    "000592",
    "512880",
    "000901",
    "159660",
    "002230",
    "518680",
    "510210",
    "159350",
    "159740",
    "159755",
    "159869",
    "588080",
    "159915",
    "159309",
    "159770",
    "601939",
    "159713",
    "512710",
    "159813",
    "159325",
    "515880",
    "512050",
    "563220",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build a P54 report for the user's watchlist.")
    parser.add_argument(
        "--scores",
        default=str(PROJECT_ROOT / "results" / "scores" / "p54_p53_deployment_guard_all_20260603_scores.csv"),
    )
    parser.add_argument("--codes", nargs="*", default=DEFAULT_WATCHLIST_CODES)
    parser.add_argument("--output-prefix", default="p54_user_watchlist_20260603")
    parser.add_argument("--top-k", type=int, default=30)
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


def code_type(code: str) -> str:
    code = str(code).zfill(6)
    if code.startswith(("159", "510", "512", "513", "515", "516", "518", "560", "562", "563", "588")):
        return "etf_or_fund"
    if code.startswith(("300", "301", "688")):
        return "growth_or_star_stock"
    return "stock"


def normalize_code(value: object) -> str:
    return str(value).split(".")[0].zfill(6)


def add_watchlist_groups(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    out["watchlist_type"] = out["code"].map(code_type)
    tech_keywords = "科技|AI|通信|电子|软件|芯片|半导体|机器人|智能|电信|京东方|科大讯飞|TCL|海康"
    medical_keywords = "医药|医疗|生物|药"
    finance_keywords = "银行|证券|金融|沪深300|纳斯达克|ETF|基金"
    out["watchlist_theme"] = "other"
    name = out["name"].fillna("").astype(str)
    out.loc[name.str.contains(tech_keywords, regex=True), "watchlist_theme"] = "tech_ai"
    out.loc[name.str.contains(medical_keywords, regex=True), "watchlist_theme"] = "medical"
    out.loc[name.str.contains(finance_keywords, regex=True) | out["watchlist_type"].eq("etf_or_fund"), "watchlist_theme"] = "etf_or_macro"
    return out


def main() -> None:
    args = parse_args()
    scores = pd.read_csv(args.scores)
    scores["code"] = scores["symbol"].map(normalize_code)
    codes = [normalize_code(code) for code in args.codes]
    requested = pd.DataFrame({"code": codes})
    requested["input_order"] = np.arange(1, len(requested) + 1)
    requested["watchlist_type"] = requested["code"].map(code_type)

    covered = requested.merge(scores, on="code", how="left", suffixes=("", "_score"))
    covered["p54_watchlist_covered"] = covered["symbol"].notna()
    scored = covered[covered["p54_watchlist_covered"]].copy()
    missing = covered[~covered["p54_watchlist_covered"]][["input_order", "code", "watchlist_type"]].copy()

    if not scored.empty:
        scored = add_watchlist_groups(scored)
        scored = scored.sort_values(["p54_deployment_score", "code"], ascending=[False, True]).reset_index(drop=True)
        scored["p54_watchlist_rank"] = np.arange(1, len(scored) + 1)
        guarded = scored[scored["p54_guard_pass"]].sort_values(["p54_deployment_score", "code"], ascending=[False, True]).copy()
        guarded["p54_watchlist_guarded_rank"] = np.arange(1, len(guarded) + 1)
        scored = scored.merge(
            guarded[["code", "p54_watchlist_guarded_rank"]],
            on="code",
            how="left",
        )
    else:
        scored = pd.DataFrame()
        guarded = pd.DataFrame()

    metrics_dir = PROJECT_ROOT / "results" / "metrics"
    scores_dir = PROJECT_ROOT / "results" / "scores"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    scores_dir.mkdir(parents=True, exist_ok=True)
    scored_path = scores_dir / f"{args.output_prefix}_covered_scores.csv"
    missing_path = scores_dir / f"{args.output_prefix}_missing.csv"
    scored.to_csv(scored_path, index=False)
    missing.to_csv(missing_path, index=False)

    top_cols = [
        "p54_watchlist_rank",
        "p54_watchlist_guarded_rank",
        "symbol",
        "name",
        "watchlist_type",
        "watchlist_theme",
        "close",
        "p54_deployment_score",
        "p53_research_score",
        "p54_deployment_rank",
        "p54_research_rank",
        "p53_percentile_h5",
        "p53_percentile_h20",
        "p53_percentile_h30",
        "ret_20d",
        "vol_20d",
        "drawdown_20d",
        "avg_amount_20d",
        "p54_risk_flags",
        "p54_explanation",
    ]
    top_cols = [col for col in top_cols if col in scored.columns]
    missing_cols = ["input_order", "code", "watchlist_type"]
    coverage_by_type = (
        covered.groupby("watchlist_type", dropna=False)["p54_watchlist_covered"]
        .agg(["count", "sum"])
        .reset_index()
        .rename(columns={"count": "requested", "sum": "covered"})
    )
    if not coverage_by_type.empty:
        coverage_by_type["coverage_rate"] = coverage_by_type["covered"] / coverage_by_type["requested"]
    guard_by_theme = (
        scored.groupby("watchlist_theme", dropna=False)["p54_guard_pass"]
        .agg(["count", "sum"])
        .reset_index()
        .rename(columns={"count": "covered", "sum": "guard_pass"})
    )
    if not guard_by_theme.empty:
        guard_by_theme["guard_pass_rate"] = guard_by_theme["guard_pass"] / guard_by_theme["covered"]

    report = [
        "# P54 User Watchlist Report",
        "",
        "This report filters the full P54 all-A TSFM deployment scores to the user's watchlist.",
        "",
        f"- requested_codes: `{len(requested)}`",
        f"- covered_by_p53_all_scoring: `{len(scored)}`",
        f"- missing_or_not_in_baostock_stock_universe: `{len(missing)}`",
        f"- guard_pass_covered: `{int(scored['p54_guard_pass'].sum()) if not scored.empty else 0}`",
        f"- scored_output: `{scored_path}`",
        f"- missing_output: `{missing_path}`",
        "",
        "## Top Covered Watchlist Candidates",
        "",
        markdown_table(scored, top_cols, args.top_k),
        "",
        "## Guarded Covered Watchlist Candidates",
        "",
        markdown_table(scored[scored["p54_guard_pass"]].sort_values("p54_watchlist_guarded_rank"), top_cols, args.top_k)
        if not scored.empty
        else "_No rows._",
        "",
        "## Coverage By Type",
        "",
        markdown_table(coverage_by_type, ["watchlist_type", "requested", "covered", "coverage_rate"]),
        "",
        "## Guard Pass By Theme",
        "",
        markdown_table(guard_by_theme, ["watchlist_theme", "covered", "guard_pass", "guard_pass_rate"])
        if not guard_by_theme.empty
        else "_No rows._",
        "",
        "## Missing Codes",
        "",
        markdown_table(missing, missing_cols),
        "",
        "## Interpretation",
        "",
        "- Missing ETF/fund codes are expected because the baostock all-A stock universe used by P53 mainly covers A-share stocks, not the full ETF universe.",
        "- For ETF-heavy watchlist analysis, use the earlier personal ETF pipeline or train a separate P53 ETF scorer.",
        "- Covered rows can use the same P53/P54 interpretation as the full all-A report: P53 is the TSFM alpha score, P54 is a deployment guard.",
        "",
    ]
    (metrics_dir / f"{args.output_prefix}_report.md").write_text("\n".join(report), encoding="utf-8")
    print(f"requested={len(requested)} covered={len(scored)} missing={len(missing)}")
    if not scored.empty:
        print(
            scored[
                [
                    "p54_watchlist_rank",
                    "p54_watchlist_guarded_rank",
                    "symbol",
                    "name",
                    "watchlist_type",
                    "close",
                    "p54_deployment_score",
                    "p53_research_score",
                    "p54_deployment_rank",
                    "p54_risk_flags",
                ]
            ]
            .head(args.top_k)
            .to_string(index=False)
        )


if __name__ == "__main__":
    main()
