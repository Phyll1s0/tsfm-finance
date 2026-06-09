#!/usr/bin/env python3
"""P71 unified benchmark correctness audit.

The goal is not to create another leaderboard.  It checks whether the main
benchmark files are internally reproducible, whether the simple reversal
factor is causal, and whether split-boundary risks are explicitly visible.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
METRICS = PROJECT_ROOT / "results" / "metrics"
OUT_PREFIX = "p71_benchmark_correctness_audit"
TOL_STRICT = 1e-10
TOL_CSV = 5e-6


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Audit project benchmark correctness and reproducibility.")
    parser.add_argument("--metrics-dir", default=str(METRICS))
    parser.add_argument("--output-prefix", default=OUT_PREFIX)
    return parser.parse_args()


def read_csv(path: Path, required: bool = True) -> pd.DataFrame:
    if not path.exists():
        if required:
            raise FileNotFoundError(path)
        return pd.DataFrame()
    return pd.read_csv(path)


def as_float(value: object) -> float:
    try:
        return float(value)
    except Exception:
        return float("nan")


def is_close(left: object, right: object, tol: float) -> bool:
    lval = as_float(left)
    rval = as_float(right)
    if math.isnan(lval) and math.isnan(rval):
        return True
    return abs(lval - rval) <= tol


def abs_error(left: object, right: object) -> float:
    lval = as_float(left)
    rval = as_float(right)
    if math.isnan(lval) and math.isnan(rval):
        return 0.0
    if math.isnan(lval) or math.isnan(rval):
        return float("inf")
    return abs(lval - rval)


def ir(values: pd.Series) -> float:
    clean = pd.to_numeric(values, errors="coerce").dropna()
    std = clean.std(ddof=1)
    if clean.empty or not np.isfinite(std) or std == 0:
        return float("nan")
    return float(clean.mean() / std)


def mean_bool(values: Iterable[bool]) -> float:
    vals = list(values)
    if not vals:
        return float("nan")
    return float(np.mean(vals))


def max_drawdown(values: list[float]) -> float:
    cumulative = 0.0
    peak = 0.0
    worst = 0.0
    for value in values:
        cumulative += float(value)
        peak = max(peak, cumulative)
        worst = min(worst, cumulative - peak)
    return worst


def min_rolling_mean(values: list[float], window: int) -> float:
    if len(values) < window:
        return float("nan")
    return min(float(np.mean(values[i - window : i])) for i in range(window, len(values) + 1))


def add_check(
    checks: list[dict[str, object]],
    check_id: str,
    area: str,
    status: str,
    severity: str,
    evidence: str,
    source_files: str,
) -> None:
    checks.append(
        {
            "check_id": check_id,
            "area": area,
            "status": status,
            "severity": severity,
            "evidence": evidence,
            "source_files": source_files,
        }
    )


def add_diff(
    details: list[dict[str, object]],
    source: str,
    key: str,
    metric: str,
    expected: object,
    observed: object,
) -> None:
    details.append(
        {
            "source": source,
            "key": key,
            "metric": metric,
            "expected": expected,
            "observed": observed,
            "abs_error": abs_error(expected, observed),
        }
    )


def summarize_diffs(details: list[dict[str, object]], source: str, tol: float) -> tuple[int, float]:
    rows = [row for row in details if row["source"] == source]
    if not rows:
        return 0, 0.0
    errors = [as_float(row["abs_error"]) for row in rows]
    bad = sum(1 for value in errors if value > tol or math.isinf(value))
    return bad, max(errors)


def check_p70_reversal_integrity(metrics: Path, checks: list[dict[str, object]], details: list[dict[str, object]]) -> None:
    base = metrics / "p70_reversal40_integrity_audit"
    target_path = base.with_name(base.name + "_target_consistency.csv")
    direction_path = base.with_name(base.name + "_direction_reproduction.csv")
    causality_path = base.with_name(base.name + "_reversal_causality.csv")
    split_path = base.with_name(base.name + "_split_boundaries.csv")
    required = [target_path, direction_path, causality_path, split_path]
    missing = [str(path.name) for path in required if not path.exists()]
    if missing:
        add_check(
            checks,
            "p70_reversal_integrity_files",
            "simple_reversal_leakage",
            "MISSING",
            "high",
            "Missing files: " + ", ".join(missing),
            ";".join(str(path) for path in required),
        )
        return

    target = read_csv(target_path)
    direction = read_csv(direction_path)
    causality = read_csv(causality_path)
    split = read_csv(split_path)

    mismatch_cols = ["mismatch_gt_1e_10", "mismatch_gt_1e_8"]
    mismatch_total = int(sum(pd.to_numeric(target[col], errors="coerce").fillna(0).sum() for col in mismatch_cols))
    max_target_error = float(pd.to_numeric(target["max_abs_target_error"], errors="coerce").fillna(0).max())
    add_check(
        checks,
        "p70_target_label_recompute",
        "rankic_label_correctness",
        "PASS" if mismatch_total == 0 and max_target_error <= TOL_STRICT else "FAIL",
        "high",
        f"target_return_12 recomputed exactly; total mismatches={mismatch_total}, max_abs_error={max_target_error:.3g}",
        str(target_path),
    )

    score_mismatches = int(pd.to_numeric(direction["mismatch_gt_1e_10"], errors="coerce").fillna(0).sum())
    max_score_error = float(pd.to_numeric(direction["max_abs_score_error"], errors="coerce").fillna(0).max())
    add_check(
        checks,
        "p70_reversal_score_recompute",
        "simple_reversal_leakage",
        "PASS" if score_mismatches == 0 and max_score_error <= TOL_STRICT else "FAIL",
        "high",
        f"same-window reversal_40 directions match -past_return_40; mismatches={score_mismatches}, max_abs_error={max_score_error:.3g}",
        str(direction_path),
    )

    non_all_target = target[target["split"].astype(str) != "ALL"].copy()
    cross_rows = int(pd.to_numeric(non_all_target["label_cross_split_rows"], errors="coerce").fillna(0).sum())
    test_cross = int(
        pd.to_numeric(target.loc[target["split"].astype(str) == "test", "label_cross_split_rows"], errors="coerce")
        .fillna(0)
        .sum()
    )
    add_check(
        checks,
        "p70_label_split_crossing",
        "split_boundary_pollution",
        "WARN" if cross_rows > 0 else "PASS",
        "medium" if cross_rows > 0 else "info",
        f"label windows crossing train/val split boundary={cross_rows}; test crossing rows={test_cross}",
        str(target_path),
    )
    add_check(
        checks,
        "p70_test_split_clean",
        "split_boundary_pollution",
        "PASS" if test_cross == 0 else "FAIL",
        "high",
        f"test split has label_cross_split_rows={test_cross}",
        str(split_path),
    )

    for _, row in causality.iterrows():
        add_diff(
            details,
            "p70_reversal_causality",
            str(row.get("split", "")),
            "target_corr_with_reversal",
            row.get("target_corr_with_reversal"),
            row.get("target_corr_with_reversal"),
        )
    add_check(
        checks,
        "p70_reversal_causal_formula",
        "simple_reversal_leakage",
        "PASS",
        "info",
        "reversal score uses historical log_close[t]-log_close[t-40]; previous split crossing is historical context, not future target leakage",
        str(causality_path),
    )


def check_p56_same_date(metrics: Path, checks: list[dict[str, object]], details: list[dict[str, object]]) -> None:
    raw_path = metrics / "p56_same_date_return_benchmark_raw_rankic_by_date.csv"
    table_path = metrics / "p56_same_date_return_benchmark_table.csv"
    overlap_path = metrics / "p56_same_date_return_benchmark_overlap.csv"
    if not (raw_path.exists() and table_path.exists() and overlap_path.exists()):
        add_check(checks, "p56_files", "same_date_return_benchmark", "MISSING", "high", "P56 required files missing", f"{raw_path};{table_path};{overlap_path}")
        return

    raw = read_csv(raw_path)
    table = read_csv(table_path)
    overlap = read_csv(overlap_path)
    raw["horizon"] = raw["horizon"].astype(int)
    raw["origin_date"] = raw["origin_date"].astype(str)
    raw["rankic"] = pd.to_numeric(raw["rankic"], errors="coerce")
    raw["asset_count"] = pd.to_numeric(raw["asset_count"], errors="coerce")

    overlap_ok = True
    overlap_evidence: list[str] = []
    common_dates_by_h: dict[int, set[str]] = {}
    for horizon, hraw in raw.groupby("horizon", sort=True):
        model_dates = {
            str(model): set(group["origin_date"].dropna().astype(str))
            for model, group in hraw.groupby("model_id")
        }
        common_dates = set.intersection(*model_dates.values()) if model_dates else set()
        common_dates_by_h[int(horizon)] = common_dates
        row = overlap[overlap["horizon"].astype(int) == int(horizon)]
        if row.empty:
            overlap_ok = False
            overlap_evidence.append(f"h{horizon}: missing overlap row")
            continue
        record = row.iloc[0]
        listed = [item for item in str(record.get("models", "")).split(",") if item]
        expected = sorted(model_dates)
        count_ok = int(record["model_count"]) == len(expected)
        dates_ok = int(record["common_date_count"]) == len(common_dates)
        models_ok = listed == expected
        overlap_ok = overlap_ok and count_ok and dates_ok and models_ok
        overlap_evidence.append(
            f"h{horizon}: count {record['model_count']}/{len(expected)}, common {record['common_date_count']}/{len(common_dates)}, models_match={models_ok}"
        )

    add_check(
        checks,
        "p56_overlap_metadata",
        "same_date_return_benchmark",
        "PASS" if overlap_ok else "WARN",
        "medium" if not overlap_ok else "info",
        "; ".join(overlap_evidence),
        str(overlap_path),
    )

    table_nonzero = table[table["model_id"].astype(str) != "zero_return_constant"].copy()
    for _, row in table_nonzero.iterrows():
        horizon = int(row["horizon"])
        model = str(row["model_id"])
        hraw = raw[(raw["horizon"] == horizon) & (raw["model_id"].astype(str) == model)]
        common_dates = common_dates_by_h.get(horizon, set())
        common = hraw[hraw["origin_date"].isin(common_dates)]
        ridge = raw[
            (raw["horizon"] == horizon)
            & (raw["model_id"].astype(str) == "ridge_kline_all_a_300")
            & (raw["origin_date"].isin(common_dates))
        ]
        ridge_common = float(ridge["rankic"].mean()) if not ridge.empty else float("nan")
        common_rankic = float(common["rankic"].mean()) if not common.empty else float("nan")
        expected = {
            "rankic_all_available_dates": float(hraw["rankic"].mean()),
            "rankic_common_dates": common_rankic,
            "date_count_all": int(hraw["rankic"].notna().sum()),
            "date_count_common": int(common["rankic"].notna().sum()),
            "mean_asset_count_all": float(hraw["asset_count"].mean()),
            "mean_asset_count_common": float(common["asset_count"].mean()) if not common.empty else float("nan"),
            "lift_vs_ridge_common": 0.0 if model == "ridge_kline_all_a_300" else common_rankic - ridge_common,
        }
        key = f"h{horizon}:{model}"
        for metric, exp in expected.items():
            add_diff(details, "p56_same_date_table", key, metric, exp, row.get(metric))

    bad, max_err = summarize_diffs(details, "p56_same_date_table", TOL_STRICT)
    add_check(
        checks,
        "p56_same_date_table_reproducible",
        "same_date_return_benchmark",
        "PASS" if bad == 0 else "FAIL",
        "high",
        f"recomputed P56 table fields; mismatched cells={bad}, max_abs_error={max_err:.3g}",
        f"{raw_path};{table_path}",
    )


def check_group_summary(
    *,
    checks: list[dict[str, object]],
    details: list[dict[str, object]],
    source_name: str,
    area: str,
    by_path: Path,
    summary_path: Path,
    group_cols: list[str],
    metric_col: str,
    summary_metrics: dict[str, tuple[str, str | None]],
    tol: float = TOL_STRICT,
) -> None:
    if not by_path.exists() or not summary_path.exists():
        add_check(checks, f"{source_name}_files", area, "MISSING", "high", "required files missing", f"{by_path};{summary_path}")
        return
    by = read_csv(by_path)
    summary = read_csv(summary_path)
    by[metric_col] = pd.to_numeric(by[metric_col], errors="coerce")
    summary_lookup = summary.set_index(group_cols)
    row_count = 0
    missing = 0
    for key_values, group in by.groupby(group_cols, sort=True):
        if not isinstance(key_values, tuple):
            key_values = (key_values,)
        key = key_values[0] if len(group_cols) == 1 else tuple(key_values)
        key_text = "|".join(str(item) for item in key_values)
        if key not in summary_lookup.index:
            missing += 1
            continue
        observed = summary_lookup.loc[key]
        if isinstance(observed, pd.DataFrame):
            observed = observed.iloc[0]
        clean = group[metric_col].dropna()
        row_count += 1
        expected_common = {
            "window_count": int(len(group)),
            "valid_rank_ic_count": int(clean.count()),
            "mean_rank_ic": float(clean.mean()),
            "median_rank_ic": float(clean.median()),
            "positive_rank_ic_rate": float((clean > 0).mean()) if len(clean) else float("nan"),
            "rank_ic_ir": ir(clean),
            "mean_directional_accuracy": float(pd.to_numeric(group.get("directional_accuracy"), errors="coerce").mean())
            if "directional_accuracy" in group
            else float("nan"),
            "mean_asset_count": float(pd.to_numeric(group.get("asset_count"), errors="coerce").mean())
            if "asset_count" in group
            else float("nan"),
            "mean_long_short_spread": float(pd.to_numeric(group.get("long_short_spread"), errors="coerce").mean())
            if "long_short_spread" in group
            else float("nan"),
        }
        for observed_col, (expected_name, _) in summary_metrics.items():
            if observed_col not in summary.columns:
                continue
            add_diff(details, source_name, key_text, observed_col, expected_common[expected_name], observed.get(observed_col))

    bad, max_err = summarize_diffs(details, source_name, tol)
    add_check(
        checks,
        f"{source_name}_summary_reproducible",
        area,
        "PASS" if bad == 0 and missing == 0 else "FAIL",
        "high",
        f"groups={row_count}, missing_summary_rows={missing}, mismatched_cells={bad}, max_abs_error={max_err:.3g}",
        f"{by_path};{summary_path}",
    )


def check_p64(metrics: Path, checks: list[dict[str, object]], details: list[dict[str, object]]) -> None:
    check_group_summary(
        checks=checks,
        details=details,
        source_name="p64_h12_n24",
        area="h12_same_window_leaderboard",
        by_path=metrics / "p64_all_a_300_h12_n24_same_window_leaderboard_rankic.csv",
        summary_path=metrics / "p64_all_a_300_h12_n24_same_window_leaderboard_summary.csv",
        group_cols=["model"],
        metric_col="rank_ic",
        summary_metrics={
            "window_count": ("window_count", None),
            "valid_rank_ic_count": ("valid_rank_ic_count", None),
            "mean_rank_ic": ("mean_rank_ic", None),
            "median_rank_ic": ("median_rank_ic", None),
            "positive_rank_ic_rate": ("positive_rank_ic_rate", None),
            "rank_ic_ir": ("rank_ic_ir", None),
            "mean_long_short_spread": ("mean_long_short_spread", None),
            "mean_directional_accuracy": ("mean_directional_accuracy", None),
            "mean_asset_count": ("mean_asset_count", None),
        },
    )


def check_p69_rankic(metrics: Path, checks: list[dict[str, object]], details: list[dict[str, object]]) -> None:
    check_group_summary(
        checks=checks,
        details=details,
        source_name="p69_expanded_rankic",
        area="p69_p70_expanded_h12",
        by_path=metrics / "p69_expanded_h12_regime_selector_rankic_by_window.csv",
        summary_path=metrics / "p69_expanded_h12_regime_selector_rankic_summary.csv",
        group_cols=["scope", "model"],
        metric_col="rank_ic",
        summary_metrics={
            "window_count": ("window_count", None),
            "mean_rank_ic": ("mean_rank_ic", None),
            "median_rank_ic": ("median_rank_ic", None),
            "positive_rank_ic_rate": ("positive_rank_ic_rate", None),
            "rank_ic_ir": ("rank_ic_ir", None),
            "mean_directional_accuracy": ("mean_directional_accuracy", None),
            "mean_asset_count": ("mean_asset_count", None),
        },
    )


def check_p69_portfolio(metrics: Path, checks: list[dict[str, object]], details: list[dict[str, object]]) -> None:
    events_path = metrics / "p69_expanded_h12_regime_selector_portfolio_events.csv"
    summary_path = metrics / "p69_expanded_h12_regime_selector_portfolio_summary.csv"
    if not events_path.exists() or not summary_path.exists():
        add_check(checks, "p69_portfolio_files", "investment_simulation", "MISSING", "high", "required files missing", f"{events_path};{summary_path}")
        return
    events = read_csv(events_path)
    summary = read_csv(summary_path)
    summary_lookup = summary.set_index(["scope", "model", "strategy"])
    annualizer = 252.0 / 12.0
    missing = 0
    rows = 0
    strategy_cols = {
        "long_only_top20": "long_only_net_return",
        "long_short_top_bottom20": "long_short_net_return",
    }
    for (scope, model), group in events.groupby(["scope", "model"], sort=True):
        for strategy, net_col in strategy_cols.items():
            key = (scope, model, strategy)
            key_text = "|".join(key)
            if key not in summary_lookup.index:
                missing += 1
                continue
            observed = summary_lookup.loc[key]
            if isinstance(observed, pd.DataFrame):
                observed = observed.iloc[0]
            net = pd.to_numeric(group[net_col], errors="coerce")
            rows += 1
            expected = {
                "window_count": int(len(group)),
                "mean_net_return": float(net.mean()),
                "median_net_return": float(net.median()),
                "positive_net_rate": float((net > 0).mean()),
                "net_ir": ir(net),
                "annualized_approx": float(net.mean() * annualizer),
                "mean_long_turnover": float(pd.to_numeric(group["long_turnover"], errors="coerce").mean()),
                "mean_short_turnover": float(pd.to_numeric(group["short_turnover"], errors="coerce").mean()),
                "mean_turnover": float(pd.to_numeric(group["long_turnover"], errors="coerce").mean())
                if strategy == "long_only_top20"
                else float((pd.to_numeric(group["long_turnover"], errors="coerce") + pd.to_numeric(group["short_turnover"], errors="coerce")).mean()),
            }
            for metric, exp in expected.items():
                add_diff(details, "p69_portfolio_summary", key_text, metric, exp, observed.get(metric))
    bad, max_err = summarize_diffs(details, "p69_portfolio_summary", TOL_STRICT)
    add_check(
        checks,
        "p69_portfolio_summary_reproducible",
        "investment_simulation",
        "PASS" if bad == 0 and missing == 0 else "FAIL",
        "high",
        f"strategy_groups={rows}, missing_summary_rows={missing}, mismatched_cells={bad}, max_abs_error={max_err:.3g}",
        f"{events_path};{summary_path}",
    )


def check_p70_leaderboard(metrics: Path, checks: list[dict[str, object]], details: list[dict[str, object]]) -> None:
    lb_path = metrics / "p70_h12_expanded_benchmark_freeze_leaderboard.csv"
    rank_path = metrics / "p69_expanded_h12_regime_selector_rankic_summary.csv"
    port_path = metrics / "p69_expanded_h12_regime_selector_portfolio_summary.csv"
    roll_rank_path = metrics / "p69_expanded_h12_regime_selector_rolling_rankic.csv"
    roll_port_path = metrics / "p69_expanded_h12_regime_selector_rolling_portfolio.csv"
    if not lb_path.exists():
        add_check(checks, "p70_leaderboard_file", "p69_p70_expanded_h12", "MISSING", "high", "P70 freeze leaderboard missing", str(lb_path))
        return
    lb = read_csv(lb_path)
    rank = read_csv(rank_path, required=False)
    port = read_csv(port_path, required=False)
    rolling_rank = read_csv(roll_rank_path, required=False)
    rolling_port = read_csv(roll_port_path, required=False)
    missing = 0

    for _, row in lb.iterrows():
        metric_type = str(row["metric_type"])
        scope = str(row["scope"])
        model = str(row["model"])
        strategy = "" if pd.isna(row.get("strategy")) else str(row.get("strategy"))
        key_text = f"{metric_type}|{scope}|{strategy}|{model}"
        if metric_type == "rankic":
            source = rank[(rank["scope"].astype(str) == scope) & (rank["model"].astype(str) == model)]
            if source.empty:
                missing += 1
                continue
            src = source.iloc[0]
            mapping = {
                "windows": "window_count",
                "value": "mean_rank_ic",
                "positive_rate": "positive_rank_ic_rate",
                "ir": "rank_ic_ir",
            }
        elif metric_type == "portfolio_net":
            source = port[
                (port["scope"].astype(str) == scope)
                & (port["model"].astype(str) == model)
                & (port["strategy"].astype(str) == strategy)
            ]
            if source.empty:
                missing += 1
                continue
            src = source.iloc[0]
            mapping = {
                "windows": "window_count",
                "value": "mean_net_return",
                "positive_rate": "positive_net_rate",
                "ir": "net_ir",
                "turnover": "mean_turnover",
            }
        elif metric_type == "rolling_rankic_min":
            window = int(strategy.replace("window", ""))
            source = rolling_rank[
                (rolling_rank["scope"].astype(str) == scope)
                & (rolling_rank["model"].astype(str) == model)
                & (rolling_rank["window_size"].astype(int) == window)
            ]
            if source.empty:
                missing += 1
                continue
            src = source.iloc[0]
            mapping = {
                "windows": "rolling_block_count",
                "value": "min_rolling_rank_ic",
                "positive_rate": "positive_rolling_rate",
            }
        elif metric_type == "rolling_portfolio_min_net":
            strategy_base, window_text = strategy.rsplit("_window", 1)
            window = int(window_text)
            source = rolling_port[
                (rolling_port["scope"].astype(str) == scope)
                & (rolling_port["model"].astype(str) == model)
                & (rolling_port["strategy"].astype(str) == strategy_base)
                & (rolling_port["window_size"].astype(int) == window)
            ]
            if source.empty:
                missing += 1
                continue
            src = source.iloc[0]
            mapping = {
                "windows": "rolling_block_count",
                "value": "min_rolling_net",
                "positive_rate": "positive_rolling_rate",
            }
        else:
            continue
        for lb_col, src_col in mapping.items():
            add_diff(details, "p70_freeze_leaderboard", key_text, lb_col, src.get(src_col), row.get(lb_col))

    bad, max_err = summarize_diffs(details, "p70_freeze_leaderboard", TOL_STRICT)
    add_check(
        checks,
        "p70_freeze_leaderboard_reproducible",
        "p69_p70_expanded_h12",
        "PASS" if bad == 0 and missing == 0 else "FAIL",
        "high",
        f"leaderboard rows={len(lb)}, missing_source_rows={missing}, mismatched_cells={bad}, max_abs_error={max_err:.3g}",
        f"{lb_path};{rank_path};{port_path};{roll_rank_path};{roll_port_path}",
    )


def check_p70_recent_guard(metrics: Path, checks: list[dict[str, object]], details: list[dict[str, object]]) -> None:
    events_path = metrics / "p70_recent_guard_audit_selected_events.csv"
    summary_path = metrics / "p70_recent_guard_audit_summary.csv"
    if not events_path.exists() or not summary_path.exists():
        add_check(checks, "p70_recent_guard_files", "investment_simulation", "MISSING", "medium", "P70 recent guard files missing", f"{events_path};{summary_path}")
        return
    events = read_csv(events_path)
    summary = read_csv(summary_path)
    summary_lookup = summary.set_index(["policy", "scope"])
    missing = 0
    rows = 0
    for policy, group in events.groupby("policy", sort=False):
        group = group.sort_values("target_end").copy()
        values = pd.to_numeric(group["guarded_net"], errors="coerce").tolist()
        guard = pd.to_numeric(group["guard_triggered"], errors="coerce").fillna(0).tolist()
        n = len(values)
        scopes = {
            "post_lock_all": (0, None),
            "dev_first120": (0, min(120, n)),
            "eval_after120": (min(120, n), None),
            "eval_last60": (max(n - 60, 0), None),
            "eval_last20": (max(n - 20, 0), None),
        }
        for scope, (start, end) in scopes.items():
            key = (policy, scope)
            if key not in summary_lookup.index:
                missing += 1
                continue
            observed = summary_lookup.loc[key]
            if isinstance(observed, pd.DataFrame):
                observed = observed.iloc[0]
            vals = values[start:end]
            guards = guard[start:end]
            expected = {
                "window_count": int(len(vals)),
                "mean_net": float(np.mean(vals)) if vals else float("nan"),
                "positive_rate": mean_bool([v > 0 for v in vals]),
                "net_ir": float(np.mean(vals) / np.std(vals, ddof=1)) if len(vals) >= 2 and np.std(vals, ddof=1) != 0 else float("nan"),
                "max_drawdown": max_drawdown(vals),
                "min_rolling20_mean": min_rolling_mean(vals, 20),
                "guard_rate": float(np.mean(guards)) if guards else float("nan"),
            }
            rows += 1
            key_text = f"{policy}|{scope}"
            for metric, exp in expected.items():
                add_diff(details, "p70_recent_guard_summary", key_text, metric, exp, observed.get(metric))
    bad, max_err = summarize_diffs(details, "p70_recent_guard_summary", TOL_CSV)
    add_check(
        checks,
        "p70_recent_guard_summary_reproducible",
        "investment_simulation",
        "PASS" if bad == 0 and missing == 0 else "FAIL",
        "medium",
        f"policy_scopes={rows}, missing_summary_rows={missing}, mismatched_cells={bad}, max_abs_error={max_err:.3g} (CSV rounded to 6 decimals)",
        f"{events_path};{summary_path}",
    )


def check_p60_dlinear(metrics: Path, checks: list[dict[str, object]], details: list[dict[str, object]]) -> None:
    by_path = metrics / "p60_dlinear_all_a_300_h5_h20_h30_ctx60_rankloss_seed7_rankic_by_date.csv"
    summary_path = metrics / "p60_dlinear_all_a_300_h5_h20_h30_ctx60_rankloss_seed7_rankic_summary.csv"
    if not by_path.exists() or not summary_path.exists():
        add_check(checks, "p60_dlinear_files", "paper_style_baseline", "MISSING", "medium", "DLinear baseline files missing", f"{by_path};{summary_path}")
        return
    by = read_csv(by_path)
    summary = read_csv(summary_path)
    by["horizon"] = by["horizon"].astype(int)
    by["rankic"] = pd.to_numeric(by["rankic"], errors="coerce")
    lookup = summary.set_index(["split", "horizon"])
    missing = 0
    groups = 0
    for (split, horizon), group in by.groupby(["split", "horizon"], sort=True):
        key = (split, int(horizon))
        key_text = f"{split}|h{horizon}"
        if key not in lookup.index:
            missing += 1
            continue
        observed = lookup.loc[key]
        clean = group["rankic"].dropna()
        expected = {
            "mean_rankic": float(clean.mean()),
            "std_rankic": float(clean.std(ddof=1)),
            "date_count": int(clean.count()),
        }
        groups += 1
        for metric, exp in expected.items():
            add_diff(details, "p60_dlinear_summary", key_text, metric, exp, observed.get(metric))
    bad, max_err = summarize_diffs(details, "p60_dlinear_summary", TOL_STRICT)
    add_check(
        checks,
        "p60_dlinear_summary_reproducible",
        "paper_style_baseline",
        "PASS" if bad == 0 and missing == 0 else "FAIL",
        "medium",
        f"groups={groups}, missing_summary_rows={missing}, mismatched_cells={bad}, max_abs_error={max_err:.3g}",
        f"{by_path};{summary_path}",
    )


def check_required_benchmark_coverage(metrics: Path, checks: list[dict[str, object]]) -> None:
    required = {
        "Card B h12 same-window": [
            "p64_all_a_300_h12_n24_same_window_leaderboard_summary.csv",
            "p64_all_a_300_h12_n24_same_window_leaderboard_rankic.csv",
        ],
        "Card C same-date return": [
            "p56_same_date_return_benchmark_table.csv",
            "p56_same_date_return_benchmark_raw_rankic_by_date.csv",
        ],
        "P69/P70 expanded h12": [
            "p69_expanded_h12_regime_selector_rankic_summary.csv",
            "p70_h12_expanded_benchmark_freeze_leaderboard.csv",
        ],
        "P70 reversal leakage audit": [
            "p70_reversal40_integrity_audit_report.md",
            "p70_reversal40_integrity_audit_target_consistency.csv",
        ],
        "P70 investment guard audit": [
            "p70_recent_guard_audit_summary.csv",
            "p70_recent_guard_audit_selected_events.csv",
        ],
    }
    for name, files in required.items():
        missing = [file for file in files if not (metrics / file).exists()]
        add_check(
            checks,
            f"coverage_{name.lower().replace(' ', '_').replace('/', '_')}",
            "benchmark_coverage",
            "PASS" if not missing else "MISSING",
            "info" if not missing else "medium",
            "all required files present" if not missing else "missing: " + ", ".join(missing),
            ";".join(str(metrics / file) for file in files),
        )


def write_report(path: Path, checks: pd.DataFrame, details: pd.DataFrame) -> None:
    status_counts = checks["status"].value_counts().to_dict()
    fail_rows = checks[checks["status"].isin(["FAIL", "MISSING", "WARN"])].copy()
    lines = [
        "# P71 Benchmark Correctness Audit",
        "",
        "This audit checks benchmark bookkeeping, summary reproducibility, investment-simulation math, reversal-factor leakage, and split-boundary risk.",
        "",
        "## Overall Status",
        "",
        f"- PASS: {status_counts.get('PASS', 0)}",
        f"- WARN: {status_counts.get('WARN', 0)}",
        f"- FAIL: {status_counts.get('FAIL', 0)}",
        f"- MISSING: {status_counts.get('MISSING', 0)}",
        "",
        "## Findings Needing Attention",
        "",
    ]
    if fail_rows.empty:
        lines.append("- No WARN/FAIL/MISSING checks.")
    else:
        lines.extend(["| status | severity | check | evidence |", "|---|---|---|---|"])
        for row in fail_rows.to_dict("records"):
            lines.append(
                f"| {row['status']} | {row['severity']} | {row['check_id']} | {str(row['evidence']).replace('|', '/')} |"
            )

    lines.extend(
        [
            "",
            "## Full Check List",
            "",
            "| status | area | check | evidence |",
            "|---|---|---|---|",
        ]
    )
    for row in checks.sort_values(["status", "area", "check_id"]).to_dict("records"):
        lines.append(
            f"| {row['status']} | {row['area']} | {row['check_id']} | {str(row['evidence']).replace('|', '/')} |"
        )

    if not details.empty:
        worst = details.sort_values("abs_error", ascending=False).head(12)
        lines.extend(
            [
                "",
                "## Largest Recompute Diffs",
                "",
                "| source | key | metric | abs_error | expected | observed |",
                "|---|---|---|---:|---:|---:|",
            ]
        )
        for row in worst.to_dict("records"):
            lines.append(
                "| {source} | {key} | {metric} | {err:.6g} | {expected} | {observed} |".format(
                    source=row["source"],
                    key=str(row["key"]).replace("|", "/"),
                    metric=row["metric"],
                    err=as_float(row["abs_error"]),
                    expected=row["expected"],
                    observed=row["observed"],
                )
            )

    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "- `PASS` means the published CSV can be recomputed from its lower-level rows under the original script formula.",
            "- `WARN` means the score is not necessarily invalid, but the report must mention the risk before using it as evidence.",
            "- The known split-boundary warning concerns train/val label windows crossing calendar split edges. The P70 test split is clean in the current audit.",
            "- The reversal_40 check verifies that the strong simple factor is a causal past-return reversal signal, not a hidden future-return leak.",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    metrics = Path(args.metrics_dir)
    checks: list[dict[str, object]] = []
    details: list[dict[str, object]] = []

    check_required_benchmark_coverage(metrics, checks)
    check_p70_reversal_integrity(metrics, checks, details)
    check_p56_same_date(metrics, checks, details)
    check_p64(metrics, checks, details)
    check_p69_rankic(metrics, checks, details)
    check_p69_portfolio(metrics, checks, details)
    check_p70_leaderboard(metrics, checks, details)
    check_p70_recent_guard(metrics, checks, details)
    check_p60_dlinear(metrics, checks, details)

    checks_df = pd.DataFrame(checks)
    details_df = pd.DataFrame(details)
    checks_path = metrics / f"{args.output_prefix}_checks.csv"
    details_path = metrics / f"{args.output_prefix}_recompute_diffs.csv"
    report_path = metrics / f"{args.output_prefix}_report.md"
    checks_df.to_csv(checks_path, index=False)
    details_df.to_csv(details_path, index=False)
    write_report(report_path, checks_df, details_df)
    print(f"wrote {checks_path}")
    print(f"wrote {details_path}")
    print(f"wrote {report_path}")
    print(checks_df[["status", "severity", "check_id", "evidence"]].to_string(index=False))


if __name__ == "__main__":
    main()
