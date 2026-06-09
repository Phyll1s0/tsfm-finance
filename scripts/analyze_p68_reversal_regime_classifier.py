from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from train_p66_reversal_residual_adapter import PROJECT_ROOT, fmt, load_directions, rank_ic


FEATURE_MODELS = [
    "p63_kline_ridge_h12",
    "p63_dlinear_h12",
    "p63_patchtst_tiny_seed2026",
    "NeoQuasar/Kronos-small",
    "NeoQuasar/Kronos-base",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="P68 date-level reversal-regime audit.")
    parser.add_argument(
        "--directions",
        default=str(
            PROJECT_ROOT
            / "results"
            / "metrics"
            / "p64_all_a_300_h12_n24_same_window_leaderboard_directions.csv"
        ),
    )
    parser.add_argument("--short-model", default="reversal_5")
    parser.add_argument("--long-model", default="reversal_40")
    parser.add_argument("--pretest-window-count", type=int, default=13)
    parser.add_argument("--min-assets", type=int, default=250)
    parser.add_argument("--output-prefix", default="p68_reversal_regime_audit")
    return parser.parse_args()


def corr_rank(left: pd.Series, right: pd.Series) -> float:
    if left.nunique(dropna=True) < 2 or right.nunique(dropna=True) < 2:
        return float("nan")
    return float(left.rank(method="average").corr(right.rank(method="average")))


def build_rankic_table(frame: pd.DataFrame, models: list[str], min_assets: int) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for (target_end, model), group in frame[frame["model"].isin(models)].groupby(["target_end", "model"], sort=True):
        group = group.dropna(subset=["true_return", "pred_return"]).drop_duplicates("symbol")
        if len(group) < min_assets:
            continue
        rows.append(
            {
                "target_end": target_end,
                "context_end": group["context_end"].iloc[0],
                "model": model,
                "asset_count": int(len(group)),
                "rank_ic": rank_ic(group),
            }
        )
    return pd.DataFrame(rows)


def date_model_frame(frame: pd.DataFrame, target_end: str, model: str) -> pd.DataFrame:
    out = frame[(frame["target_end"] == target_end) & (frame["model"] == model)].copy()
    return out.drop_duplicates("symbol")[["symbol", "pred_return"]].rename(columns={"pred_return": model})


def build_date_features(frame: pd.DataFrame, dates: list[str], short_model: str, long_model: str) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for date in dates:
        short = date_model_frame(frame, date, short_model)
        long = date_model_frame(frame, date, long_model)
        merged = short.merge(long, on="symbol", how="inner")
        if merged.empty:
            continue
        short_score = merged[short_model].astype(float)
        long_score = merged[long_model].astype(float)
        short_rank = short_score.rank(method="average", pct=True) - 0.5
        long_rank = long_score.rank(method="average", pct=True) - 0.5
        row: dict[str, object] = {
            "target_end": date,
            "asset_count": int(len(merged)),
            "short_score_mean": float(short_score.mean()),
            "short_score_std": float(short_score.std(ddof=0)),
            "long_score_mean": float(long_score.mean()),
            "long_score_std": float(long_score.std(ddof=0)),
            "short_long_rank_corr": corr_rank(short_score, long_score),
            "short_long_rank_abs_gap": float((short_rank - long_rank).abs().mean()),
            "market_past5_proxy": float(-short_score.mean()),
            "market_past40_proxy": float(-long_score.mean()),
            "market_past5_minus_past40_proxy": float((-short_score.mean()) - (-long_score.mean())),
            "short_dispersion_over_long": float(short_score.std(ddof=0) / (long_score.std(ddof=0) + 1e-12)),
        }
        for model in FEATURE_MODELS:
            other = date_model_frame(frame, date, model)
            other_merged = merged.merge(other, on="symbol", how="inner")
            safe = model.replace("/", "_").replace("-", "_").lower()
            if len(other_merged) < 2:
                row[f"{safe}_corr_short"] = np.nan
                row[f"{safe}_corr_long"] = np.nan
                row[f"{safe}_score_std"] = np.nan
                continue
            row[f"{safe}_corr_short"] = corr_rank(other_merged[model], other_merged[short_model])
            row[f"{safe}_corr_long"] = corr_rank(other_merged[model], other_merged[long_model])
            row[f"{safe}_score_std"] = float(other_merged[model].std(ddof=0))
        rows.append(row)
    return pd.DataFrame(rows)


def assign_split(date_table: pd.DataFrame, pretest_count: int) -> pd.DataFrame:
    dates = sorted(date_table["target_end"].unique())
    pretest = set(dates[:pretest_count])
    out = date_table.copy()
    out["split"] = np.where(out["target_end"].isin(pretest), "pretest", "test")
    return out


def evaluate_prediction(date_table: pd.DataFrame, pred_short: pd.Series, rule_name: str) -> pd.DataFrame:
    out = date_table[["target_end", "split", "short_rank_ic", "long_rank_ic", "short_wins"]].copy()
    out["rule"] = rule_name
    out["pred_short"] = pred_short.astype(bool).to_numpy()
    out["selected_model"] = np.where(out["pred_short"], "reversal_5", "reversal_40")
    out["selected_rank_ic"] = np.where(out["pred_short"], out["short_rank_ic"], out["long_rank_ic"])
    out["correct_winner"] = out["pred_short"] == out["short_wins"]
    return out


def summarize_rules(rule_rows: pd.DataFrame) -> pd.DataFrame:
    return (
        rule_rows.groupby(["split", "rule"], as_index=False)
        .agg(
            window_count=("selected_rank_ic", "size"),
            mean_selected_rank_ic=("selected_rank_ic", "mean"),
            median_selected_rank_ic=("selected_rank_ic", "median"),
            winner_accuracy=("correct_winner", "mean"),
            short_pick_rate=("pred_short", "mean"),
        )
        .sort_values(["split", "mean_selected_rank_ic"], ascending=[True, False])
    )


def build_rules(date_table: pd.DataFrame, pretest_count: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows: list[pd.DataFrame] = []
    rows.append(evaluate_prediction(date_table, pd.Series(False, index=date_table.index), "always_long_reversal_40"))
    rows.append(evaluate_prediction(date_table, pd.Series(True, index=date_table.index), "always_short_reversal_5"))
    rows.append(evaluate_prediction(date_table, date_table["short_wins"], "oracle_winner_non_deployable"))

    feature_cols = [
        col
        for col in date_table.columns
        if col
        not in {
            "target_end",
            "context_end",
            "split",
            "short_rank_ic",
            "long_rank_ic",
            "short_wins",
            "oracle_rank_ic",
            "asset_count",
        }
        and pd.api.types.is_numeric_dtype(date_table[col])
    ]
    pretest = date_table[date_table["split"] == "pretest"]
    for col in feature_cols:
        clean = pretest[col].dropna()
        if clean.nunique() < 2:
            continue
        thresholds = sorted(set(float(x) for x in clean.quantile([0.25, 0.5, 0.75]).to_list()))
        for threshold in thresholds:
            for op in [">=", "<="]:
                if op == ">=":
                    pred = date_table[col] >= threshold
                else:
                    pred = date_table[col] <= threshold
                rule_name = f"{col}{op}{threshold:.6g}"
                rows.append(evaluate_prediction(date_table, pred.fillna(False), rule_name))
    all_rules = pd.concat(rows, ignore_index=True)
    summary = summarize_rules(all_rules)
    deployable = summary[~summary["rule"].eq("oracle_winner_non_deployable")].copy()
    pretest_summary = deployable[deployable["split"] == "pretest"].copy()
    selected_rule = pretest_summary.sort_values(
        ["mean_selected_rank_ic", "winner_accuracy", "short_pick_rate", "rule"],
        ascending=[False, False, True, True],
    ).head(1)
    if selected_rule.empty:
        raise RuntimeError("No deployable rule found.")
    selected_rule_name = str(selected_rule.iloc[0]["rule"])
    selected = all_rules[all_rules["rule"] == selected_rule_name].copy()
    selected["rule"] = "validation_locked_regime_rule"
    all_rules = pd.concat([all_rules, selected], ignore_index=True)
    summary = summarize_rules(all_rules)
    return all_rules, summary


def write_report(
    path: Path,
    date_table: pd.DataFrame,
    rule_summary: pd.DataFrame,
    rule_rows: pd.DataFrame,
) -> None:
    locked = rule_summary[rule_summary["rule"] == "validation_locked_regime_rule"].copy()
    locked_test = locked[locked["split"] == "test"]
    locked_pre = locked[locked["split"] == "pretest"]
    always_short_test = rule_summary[(rule_summary["split"] == "test") & (rule_summary["rule"] == "always_short_reversal_5")]
    always_long_test = rule_summary[(rule_summary["split"] == "test") & (rule_summary["rule"] == "always_long_reversal_40")]
    test_delta_short = (
        float(locked_test.iloc[0]["mean_selected_rank_ic"] - always_short_test.iloc[0]["mean_selected_rank_ic"])
        if not locked_test.empty and not always_short_test.empty
        else np.nan
    )
    test_delta_long = (
        float(locked_test.iloc[0]["mean_selected_rank_ic"] - always_long_test.iloc[0]["mean_selected_rank_ic"])
        if not locked_test.empty and not always_long_test.empty
        else np.nan
    )
    locked_rule_name = ""
    selected_rows = rule_rows[rule_rows["rule"] == "validation_locked_regime_rule"]
    if not selected_rows.empty:
        # The selected rows duplicate the underlying deployable rule; infer it from equal predictions in pretest.
        candidates = rule_rows[rule_rows["rule"] != "validation_locked_regime_rule"]["rule"].unique()
        locked_pred = selected_rows.sort_values("target_end")["pred_short"].to_numpy()
        for candidate in candidates:
            cand = rule_rows[rule_rows["rule"] == candidate].sort_values("target_end")
            if len(cand) == len(locked_pred) and np.array_equal(cand["pred_short"].to_numpy(), locked_pred):
                locked_rule_name = str(candidate)
                break
    verdict = "positive" if np.isfinite(test_delta_short) and test_delta_short > 0 else "negative"
    lines = [
        "# P68 Reversal Regime Audit",
        "",
        "P68 asks whether a deployable date-level rule can predict when short reversal beats long reversal.",
        "",
        "The features use only model scores and past-return proxies available at context time. Future returns are used only to score which baseline actually won.",
        "",
        "## Locked Rule",
        "",
        f"- selected underlying rule: `{locked_rule_name}`",
        f"- pretest selected RankIC: {fmt(float(locked_pre.iloc[0]['mean_selected_rank_ic'])) if not locked_pre.empty else 'n/a'}",
        f"- test selected RankIC: {fmt(float(locked_test.iloc[0]['mean_selected_rank_ic'])) if not locked_test.empty else 'n/a'}",
        f"- test delta vs reversal_5: {fmt(test_delta_short)}",
        f"- test delta vs reversal_40: {fmt(test_delta_long)}",
        f"- verdict: `{verdict}`",
        "",
        "## Rule Summary",
        "",
        "| split | rule | windows | selected RankIC | winner accuracy | short pick rate |",
        "|---|---|---:|---:|---:|---:|",
    ]
    display_rules = rule_summary[
        rule_summary["rule"].isin(
            [
                "always_long_reversal_40",
                "always_short_reversal_5",
                "oracle_winner_non_deployable",
                "validation_locked_regime_rule",
            ]
        )
    ].sort_values(["split", "mean_selected_rank_ic"], ascending=[True, False])
    for row in display_rules.to_dict("records"):
        lines.append(
            f"| {row['split']} | {row['rule']} | {int(row['window_count'])} | "
            f"{fmt(row['mean_selected_rank_ic'])} | {float(row['winner_accuracy']):.2%} | {float(row['short_pick_rate']):.2%} |"
        )
    lines.extend(
        [
            "",
            "## Date-Level Winners",
            "",
            "| date | split | short RankIC | long RankIC | winner |",
            "|---|---|---:|---:|---|",
        ]
    )
    for row in date_table.sort_values("target_end").to_dict("records"):
        winner = "reversal_5" if bool(row["short_wins"]) else "reversal_40"
        lines.append(
            f"| {row['target_end']} | {row['split']} | {fmt(row['short_rank_ic'])} | "
            f"{fmt(row['long_rank_ic'])} | {winner} |"
        )
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    raw = load_directions(Path(args.directions))
    models = [args.short_model, args.long_model] + FEATURE_MODELS
    rankic = build_rankic_table(raw, models, args.min_assets)
    pivot = rankic.pivot(index="target_end", columns="model", values="rank_ic").reset_index()
    pivot = pivot.dropna(subset=[args.short_model, args.long_model]).copy()
    pivot = pivot.rename(columns={args.short_model: "short_rank_ic", args.long_model: "long_rank_ic"})
    pivot["short_wins"] = pivot["short_rank_ic"] > pivot["long_rank_ic"]
    pivot["oracle_rank_ic"] = pivot[["short_rank_ic", "long_rank_ic"]].max(axis=1)
    context = rankic.groupby("target_end", as_index=False)["context_end"].first()
    pivot = pivot.merge(context, on="target_end", how="left")
    dates = sorted(pivot["target_end"].unique())
    features = build_date_features(raw, dates, args.short_model, args.long_model)
    date_table = pivot.merge(features, on="target_end", how="left")
    date_table = assign_split(date_table, args.pretest_window_count)
    rule_rows, rule_summary = build_rules(date_table, args.pretest_window_count)

    metrics_dir = PROJECT_ROOT / "results" / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    prefix = args.output_prefix
    paths = {
        "date_table": metrics_dir / f"{prefix}_date_table.csv",
        "rule_rows": metrics_dir / f"{prefix}_rule_rows.csv",
        "rule_summary": metrics_dir / f"{prefix}_rule_summary.csv",
        "report": metrics_dir / f"{prefix}_report.md",
    }
    date_table.to_csv(paths["date_table"], index=False)
    rule_rows.to_csv(paths["rule_rows"], index=False)
    rule_summary.to_csv(paths["rule_summary"], index=False)
    write_report(paths["report"], date_table, rule_summary, rule_rows)
    for path in paths.values():
        print(f"wrote {path}")
    print(rule_summary[rule_summary["rule"].isin(["always_long_reversal_40", "always_short_reversal_5", "oracle_winner_non_deployable", "validation_locked_regime_rule"])].to_string(index=False))


if __name__ == "__main__":
    main()
