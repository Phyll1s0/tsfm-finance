from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="P43 unified finance effect score for all-A RankIC/cost/frozen/board-neutral benchmarks."
    )
    parser.add_argument(
        "--metrics-dir",
        default=str(PROJECT_ROOT / "results" / "metrics"),
        help="Directory containing P30-P33 metric CSVs.",
    )
    parser.add_argument(
        "--leaderboard-output",
        default=str(PROJECT_ROOT / "results" / "metrics" / "p43_finance_effect_leaderboard.csv"),
    )
    parser.add_argument(
        "--contradiction-output",
        default=str(PROJECT_ROOT / "results" / "metrics" / "p43_finance_effect_contradiction_audit.csv"),
    )
    parser.add_argument(
        "--selection-output",
        default=str(PROJECT_ROOT / "results" / "metrics" / "p43_finance_effect_selection.csv"),
    )
    parser.add_argument(
        "--report-output",
        default=str(PROJECT_ROOT / "results" / "metrics" / "p43_finance_effect_report.md"),
    )
    return parser.parse_args()


def read_csv_if_exists(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path)


def first_present(row: pd.Series, columns: list[str]) -> float:
    for column in columns:
        if column in row.index and pd.notna(row[column]):
            return float(row[column])
    return float("nan")


def first_text(row: pd.Series, columns: list[str], default: str = "") -> str:
    for column in columns:
        if column in row.index and pd.notna(row[column]):
            return str(row[column])
    return default


def normalize_column(values: pd.Series, higher_is_better: bool = True) -> pd.Series:
    values = values.astype(float)
    if values.notna().sum() <= 1:
        return pd.Series(np.zeros(len(values)), index=values.index, dtype=float)
    lo = values.quantile(0.05)
    hi = values.quantile(0.95)
    clipped = values.clip(lo, hi)
    denom = hi - lo
    if not np.isfinite(denom) or abs(denom) < 1e-12:
        out = pd.Series(np.zeros(len(values)), index=values.index, dtype=float)
    else:
        out = (clipped - lo) / denom
    if not higher_is_better:
        out = 1.0 - out
    return out.fillna(0.0)


def add_row(rows: list[dict], **kwargs: object) -> None:
    base = {
        "source": "",
        "horizon": np.nan,
        "model": "",
        "sample_label": "",
        "all_rankic": np.nan,
        "frozen_rankic": np.nan,
        "board_neutral_rankic": np.nan,
        "within_board_rankic": np.nan,
        "positive_rate": np.nan,
        "all_net_long_only": np.nan,
        "frozen_net_long_only": np.nan,
        "top_minus_bottom": np.nan,
        "turnover": np.nan,
        "top_risk_score": np.nan,
        "notes": "",
    }
    base.update(kwargs)
    rows.append(base)


def load_p30(metrics_dir: Path) -> list[dict]:
    rows: list[dict] = []
    summary = read_csv_if_exists(metrics_dir / "p30_all_a_scale_effect_summary.csv")
    if summary.empty:
        return rows
    for _, row in summary.iterrows():
        sample_label = first_text(row, ["scale_label", "sample_label", "sample_size", "scale_size"], "unknown")
        score_name = first_text(row, ["score", "score_name", "model"], "unknown")
        add_row(
            rows,
            source="P30 scale",
            horizon=int(row["horizon"]),
            model=f"p30_{sample_label}_{score_name}",
            sample_label=sample_label,
            all_rankic=first_present(row, ["test_rankic_mean", "rankic_mean", "mean_rankic"]),
            positive_rate=first_present(row, ["test_rankic_positive_rate", "rankic_positive_rate", "positive_rate"]),
            all_net_long_only=first_present(row, ["mean_net_long_only_return", "net_long_only"]),
            top_minus_bottom=first_present(row, ["mean_top_minus_bottom_return", "top_minus_bottom_return"]),
            turnover=first_present(row, ["mean_turnover", "turnover"]),
            notes="scale baseline; no frozen/board-neutral audit",
        )
    return rows


def load_p31_family(metrics_dir: Path) -> list[dict]:
    rows: list[dict] = []
    for filename, source, prefix in [
        ("p31_all_a_nonlinear_residual_summary.csv", "P31 1000 nonlinear", "p31"),
        ("p31b_all_a_nonlinear_residual_3000_summary.csv", "P31b 3000 nonlinear", "p31b"),
    ]:
        summary = read_csv_if_exists(metrics_dir / filename)
        if summary.empty:
            continue
        for _, row in summary.iterrows():
            sample_label = first_text(row, ["sample_label"], "all_a")
            model_name = f"{prefix}_{sample_label}_{row['model']}"
            add_row(
                rows,
                source=source,
                horizon=int(row["horizon"]),
                model=model_name,
                sample_label=sample_label,
                all_rankic=first_present(row, ["test_rankic_mean", "rankic_mean", "mean_rankic"]),
                positive_rate=first_present(row, ["test_rankic_positive_rate", "rankic_positive_rate", "positive_rate"]),
                all_net_long_only=first_present(row, ["mean_net_long_only_return", "net_long_only"]),
                top_minus_bottom=first_present(row, ["mean_top_minus_bottom_return", "top_minus_bottom_return"]),
                turnover=first_present(row, ["mean_turnover", "turnover"]),
                notes="nonlinear baseline; frozen may be filled by P32 for P31b",
            )
    frozen = read_csv_if_exists(metrics_dir / "p32_all_a_frozen_tail_audit_summary.csv")
    if not frozen.empty:
        for _, row in frozen.iterrows():
            if str(row.get("period", "")) == "all_test":
                continue
            add_row(
                rows,
                source="P32 frozen-tail P31b",
                horizon=int(row["horizon"]),
                model=f"p31b_3000_{row['model']}",
                sample_label="3000",
                frozen_rankic=first_present(row, ["rankic_mean"]),
                positive_rate=first_present(row, ["rankic_positive_rate"]),
                frozen_net_long_only=first_present(row, ["mean_net_long_only_return"]),
                top_minus_bottom=first_present(row, ["mean_top_minus_bottom_return"]),
                turnover=first_present(row, ["mean_turnover"]),
                notes="frozen-tail audit only; merged by source/model/horizon",
            )
    return rows


def load_p33(metrics_dir: Path) -> list[dict]:
    rows: list[dict] = []
    summary = read_csv_if_exists(metrics_dir / "p33_board_neutral_moe_summary.csv")
    if not summary.empty:
        for _, row in summary.iterrows():
            model_name = f"p33_{row['model']}"
            add_row(
                rows,
                source="P33 board-neutral MoE",
                horizon=int(row["horizon"]),
                model=model_name,
                sample_label=str(row.get("sample_label", "3000")),
                all_rankic=first_present(row, ["raw_rankic_mean"]),
                board_neutral_rankic=first_present(row, ["board_neutral_rankic_mean"]),
                within_board_rankic=first_present(row, ["within_board_rankic_mean"]),
                positive_rate=first_present(row, ["board_neutral_positive_rate", "raw_positive_rate"]),
                all_net_long_only=first_present(row, ["mean_net_long_only_return"]),
                top_minus_bottom=first_present(row, ["mean_top_minus_bottom_return"]),
                turnover=first_present(row, ["mean_turnover"]),
                notes="board-neutral/cost audit",
            )
    audit = read_csv_if_exists(metrics_dir / "p33_cost_aware_board_selector_audit.csv")
    if not audit.empty:
        for _, row in audit.iterrows():
            is_frozen = str(row.get("period", "")).startswith("frozen")
            model_name = f"p33_{row['model']}"
            add_row(
                rows,
                source="P33 selector audit",
                horizon=int(row["horizon"]),
                model=model_name,
                sample_label=str(row.get("sample_label", "3000")),
                all_rankic=np.nan if is_frozen else first_present(row, ["rankic_mean_raw_rankic"]),
                frozen_rankic=first_present(row, ["rankic_mean_raw_rankic"]) if is_frozen else np.nan,
                board_neutral_rankic=first_present(row, ["rankic_mean_board_neutral_rankic"]),
                positive_rate=first_present(row, ["positive_rate_board_neutral_rankic", "positive_rate_raw_rankic"]),
                all_net_long_only=np.nan if is_frozen else first_present(row, ["mean_net_long_only_return"]),
                frozen_net_long_only=first_present(row, ["mean_net_long_only_return"]) if is_frozen else np.nan,
                top_minus_bottom=first_present(row, ["mean_top_minus_bottom_return"]),
                turnover=first_present(row, ["mean_turnover"]),
                notes=f"selector audit period={row.get('period', '')}",
            )
    return rows


def load_p44(metrics_dir: Path) -> list[dict]:
    rows: list[dict] = []
    summary = read_csv_if_exists(metrics_dir / "p44_soft_moe_summary.csv")
    if summary.empty:
        return rows
    for _, row in summary.iterrows():
        add_row(
            rows,
            source="P44 constrained soft MoE",
            horizon=int(row["horizon"]),
            model=f"p44_{row['model']}",
            sample_label=str(row.get("sample_label", "3000")),
            all_rankic=first_present(row, ["raw_rankic_mean"]),
            board_neutral_rankic=first_present(row, ["board_neutral_rankic_mean"]),
            within_board_rankic=first_present(row, ["within_board_rankic_mean"]),
            positive_rate=first_present(row, ["board_neutral_positive_rate", "raw_positive_rate"]),
            all_net_long_only=first_present(row, ["mean_net_long_only_return"]),
            top_minus_bottom=first_present(row, ["mean_top_minus_bottom_return"]),
            turnover=first_present(row, ["mean_turnover"]),
            notes="soft MoE no frozen audit yet; requires P46 rolling/frozen follow-up",
        )
    return rows


def load_p45(metrics_dir: Path) -> list[dict]:
    rows: list[dict] = []
    summary = read_csv_if_exists(metrics_dir / "p45_risk_aware_summary.csv")
    if summary.empty:
        return rows
    for _, row in summary.iterrows():
        add_row(
            rows,
            source="P45 risk-aware ranker",
            horizon=int(row["horizon"]),
            model=f"p45_{row['model']}",
            sample_label=str(row.get("sample_label", "1000")),
            all_rankic=first_present(row, ["raw_rankic_mean"]),
            board_neutral_rankic=first_present(row, ["board_neutral_rankic_mean"]),
            within_board_rankic=first_present(row, ["within_board_rankic_mean"]),
            positive_rate=first_present(row, ["board_neutral_positive_rate", "raw_positive_rate"]),
            all_net_long_only=first_present(row, ["mean_net_long_only_return"]),
            top_minus_bottom=first_present(row, ["mean_top_minus_bottom_return"]),
            turnover=first_present(row, ["mean_turnover"]),
            top_risk_score=first_present(row, ["top_mean_risk_score"]),
            notes="risk-aware training no frozen audit yet; static ST proxy limitation",
        )
    return rows


def merge_rows(rows: list[dict]) -> pd.DataFrame:
    raw = pd.DataFrame(rows)
    if raw.empty:
        return raw
    raw["horizon"] = raw["horizon"].astype(int)
    key_cols = ["horizon", "model"]
    text_cols = ["source", "sample_label", "notes"]
    metric_cols = [column for column in raw.columns if column not in key_cols + text_cols]
    records: list[dict] = []
    for key, group in raw.groupby(key_cols, sort=True):
        record = {"horizon": key[0], "model": key[1]}
        record["source"] = " + ".join(sorted(set(group["source"].dropna().astype(str))))
        record["sample_label"] = " + ".join(sorted(set(group["sample_label"].dropna().astype(str))))
        record["notes"] = " | ".join(sorted(set(group["notes"].dropna().astype(str))))
        for column in metric_cols:
            values = group[column].dropna()
            record[column] = float(values.mean()) if not values.empty else np.nan
        records.append(record)
    return pd.DataFrame(records)


def add_primary_metrics(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    out["rankic_primary"] = out["frozen_rankic"].combine_first(out["all_rankic"])
    out["neutral_primary"] = out["board_neutral_rankic"].combine_first(out["all_rankic"])
    out["net_primary"] = out["frozen_net_long_only"].combine_first(out["all_net_long_only"])
    out["spread_primary"] = out["top_minus_bottom"]
    out["turnover_primary"] = out["turnover"]
    out["risk_exposure_primary"] = out["top_risk_score"]
    coverage_cols = [
        "frozen_rankic",
        "board_neutral_rankic",
        "net_primary",
        "spread_primary",
        "turnover_primary",
    ]
    out["audit_coverage"] = out[coverage_cols].notna().mean(axis=1)
    return out


def score(frame: pd.DataFrame) -> pd.DataFrame:
    out = add_primary_metrics(frame)
    pieces: list[pd.DataFrame] = []
    for horizon, group in out.groupby("horizon", sort=True):
        group = group.copy()
        group["rankic_score"] = normalize_column(group["rankic_primary"], True)
        group["neutral_score"] = normalize_column(group["neutral_primary"], True)
        group["net_score"] = normalize_column(group["net_primary"], True)
        group["spread_score"] = normalize_column(group["spread_primary"], True)
        group["positive_rate_score"] = normalize_column(group["positive_rate"], True)
        group["turnover_score"] = normalize_column(group["turnover_primary"], False)
        if group["risk_exposure_primary"].notna().any():
            risk_values = group["risk_exposure_primary"].fillna(group["risk_exposure_primary"].median())
            group["risk_exposure_score"] = normalize_column(risk_values, False)
        else:
            group["risk_exposure_score"] = 0.5
        raw_effect = (
            0.30 * group["rankic_score"]
            + 0.25 * group["neutral_score"]
            + 0.25 * group["net_score"]
            + 0.10 * group["spread_score"]
            + 0.10 * group["positive_rate_score"]
            + 0.10 * group["turnover_score"]
            + 0.10 * group["risk_exposure_score"]
        )
        group["finance_effect_score_raw"] = raw_effect
        group["finance_effect_score"] = raw_effect * (0.85 + 0.15 * group["audit_coverage"])
        pieces.append(group)
    return pd.concat(pieces, ignore_index=True).sort_values(["horizon", "finance_effect_score"], ascending=[True, False])


def contradiction_audit(scored: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict] = []
    for horizon, group in scored.groupby("horizon", sort=True):
        rankic_cut = group["rankic_primary"].quantile(0.75)
        net_median = group["net_primary"].median()
        turnover_cut = group["turnover_primary"].quantile(0.75)
        for _, row in group.iterrows():
            flags: list[str] = []
            if pd.notna(row["rankic_primary"]) and pd.notna(row["net_primary"]):
                if row["rankic_primary"] >= rankic_cut and row["net_primary"] < net_median:
                    flags.append("high_rankic_low_net")
            if pd.notna(row["turnover_primary"]) and row["turnover_primary"] >= turnover_cut:
                flags.append("high_turnover")
            if pd.notna(row["all_rankic"]) and pd.notna(row["frozen_rankic"]):
                if row["frozen_rankic"] < row["all_rankic"] - 0.02:
                    flags.append("frozen_decay_gt_0p02")
            if pd.notna(row["all_rankic"]) and pd.notna(row["board_neutral_rankic"]):
                if row["board_neutral_rankic"] < row["all_rankic"] - 0.01:
                    flags.append("board_beta_exposure")
            if row["audit_coverage"] < 0.8:
                flags.append("incomplete_audit")
            if flags:
                rows.append(
                    {
                        "horizon": row["horizon"],
                        "model": row["model"],
                        "finance_effect_score": row["finance_effect_score"],
                        "rankic_primary": row["rankic_primary"],
                        "net_primary": row["net_primary"],
                        "turnover_primary": row["turnover_primary"],
                        "audit_coverage": row["audit_coverage"],
                        "flags": ",".join(flags),
                    }
                )
    return pd.DataFrame(rows).sort_values(["horizon", "finance_effect_score"], ascending=[True, False])


def select_models(scored: pd.DataFrame) -> pd.DataFrame:
    rows: list[pd.Series] = []
    for _, group in scored.groupby("horizon", sort=True):
        rows.append(group.sort_values("finance_effect_score", ascending=False).iloc[0])
    selection = pd.DataFrame(rows)
    return selection[
        [
            "horizon",
            "model",
            "source",
            "finance_effect_score",
            "rankic_primary",
            "neutral_primary",
            "net_primary",
            "spread_primary",
            "turnover_primary",
            "risk_exposure_primary",
            "audit_coverage",
        ]
    ].sort_values("horizon")


def write_report(scored: pd.DataFrame, selection: pd.DataFrame, contradictions: pd.DataFrame, args: argparse.Namespace) -> None:
    path = Path(args.report_output)
    path.parent.mkdir(parents=True, exist_ok=True)
    top = (
        scored.sort_values(["horizon", "finance_effect_score"], ascending=[True, False])
        .groupby("horizon", as_index=False)
        .head(5)
    )
    lines = [
        "# P43 Finance Effect Score",
        "",
        "目的：把后续模型升级的裁判从单一 RankIC 改成金融任务更合理的综合口径。",
        "",
        "综合分定义：",
        "",
        "```text",
        "score = 0.30 * frozen/all RankIC",
        "      + 0.25 * board-neutral RankIC",
        "      + 0.25 * frozen/all net long-only return",
        "      + 0.10 * top-bottom spread",
        "      + 0.10 * positive RankIC rate",
        "      + 0.10 * turnover score",
        "      + 0.10 * low top-risk exposure score when available",
        "再乘以 audit coverage penalty，缺少 frozen 或 board-neutral 审计的模型会轻微降权。",
        "```",
        "",
        "## Selected Models",
        "",
        selection.to_markdown(index=False, floatfmt=".6f"),
        "",
        "## Top 5 Per Horizon",
        "",
        top[
            [
                "horizon",
                "model",
                "source",
                "finance_effect_score",
                "rankic_primary",
                "neutral_primary",
                "net_primary",
                "spread_primary",
                "turnover_primary",
                "risk_exposure_primary",
                "audit_coverage",
            ]
        ].to_markdown(index=False, floatfmt=".6f"),
        "",
        "## Contradiction Audit",
        "",
    ]
    if contradictions.empty:
        lines.append("No contradictions detected by the current rules.")
    else:
        lines.append(contradictions.to_markdown(index=False, floatfmt=".6f"))
    lines.extend(
        [
            "",
            "## Interpretation Rules",
            "",
            "- `high_rankic_low_net`：排序相关性强，但扣成本后的 long-only 效果不足，不能直接当部署冠军。",
            "- `high_turnover`：模型可能用过于短期的噪声换取 RankIC，需要 P45 做 turnover-aware calibration。",
            "- `frozen_decay_gt_0p02`：尾部验证明显弱于全测试，需要 P46 rolling 检查年份依赖。",
            "- `board_beta_exposure`：raw RankIC 明显高于 board-neutral，说明可能押板块 beta。",
            "- `incomplete_audit`：缺少 frozen 或 board-neutral 口径，结论暂时降级。",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    metrics_dir = Path(args.metrics_dir)
    rows = []
    rows.extend(load_p30(metrics_dir))
    rows.extend(load_p31_family(metrics_dir))
    rows.extend(load_p33(metrics_dir))
    rows.extend(load_p44(metrics_dir))
    rows.extend(load_p45(metrics_dir))
    merged = merge_rows(rows)
    if merged.empty:
        raise FileNotFoundError(f"No P30-P33 metric files found in {metrics_dir}")
    scored = score(merged)
    contradictions = contradiction_audit(scored)
    selection = select_models(scored)
    for output in [args.leaderboard_output, args.contradiction_output, args.selection_output, args.report_output]:
        Path(output).parent.mkdir(parents=True, exist_ok=True)
    scored.to_csv(args.leaderboard_output, index=False)
    contradictions.to_csv(args.contradiction_output, index=False)
    selection.to_csv(args.selection_output, index=False)
    write_report(scored, selection, contradictions, args)
    print(f"Saved leaderboard: {args.leaderboard_output}")
    print(f"Saved contradictions: {args.contradiction_output}")
    print(f"Saved selection: {args.selection_output}")
    print(f"Saved report: {args.report_output}")
    print(selection.to_string(index=False))


if __name__ == "__main__":
    main()
