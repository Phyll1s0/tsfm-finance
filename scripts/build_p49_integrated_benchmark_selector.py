from __future__ import annotations

import argparse
import csv
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="P49 integrated benchmark selector summary.")
    parser.add_argument(
        "--p47-selection",
        default=str(PROJECT_ROOT / "results" / "metrics" / "p47_rolling_model_selector.csv"),
    )
    parser.add_argument(
        "--p49-drawdown",
        default=str(PROJECT_ROOT / "results" / "metrics" / "p49_drawdown_aware_selector.csv"),
    )
    parser.add_argument(
        "--p49-calibration",
        default=str(PROJECT_ROOT / "results" / "metrics" / "p49_horizon_specific_calibration_summary.csv"),
    )
    parser.add_argument(
        "--p49-stability",
        default=str(PROJECT_ROOT / "results" / "metrics" / "p49_topk_stability_selection.csv"),
    )
    parser.add_argument(
        "--p49-risk-gate",
        default=str(PROJECT_ROOT / "results" / "metrics" / "p49_risk_gate_threshold_summary.csv"),
    )
    parser.add_argument(
        "--p48-summary",
        default=str(PROJECT_ROOT / "results" / "metrics" / "p48_lowmem_rolling_summary.csv"),
    )
    parser.add_argument(
        "--output",
        default=str(PROJECT_ROOT / "results" / "metrics" / "p49_integrated_benchmark_selector_report.md"),
    )
    return parser.parse_args()


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def as_float(value: object) -> float:
    if value is None:
        return float("nan")
    text = str(value).strip()
    if not text:
        return float("nan")
    try:
        return float(text)
    except ValueError:
        return float("nan")


def find(rows: list[dict[str, str]], **criteria: object) -> dict[str, str] | None:
    for row in rows:
        ok = True
        for key, expected in criteria.items():
            if str(row.get(key, "")) != str(expected):
                ok = False
                break
        if ok:
            return row
    return None


def fmt(value: object) -> str:
    if isinstance(value, float):
        return f"{value:.6f}"
    return str(value)


def markdown_table(rows: list[dict[str, object]], columns: list[str]) -> str:
    lines = ["| " + " | ".join(columns) + " |", "| " + " | ".join(["---"] * len(columns)) + " |"]
    for row in rows:
        lines.append("| " + " | ".join(fmt(row.get(column, "")) for column in columns) + " |")
    return "\n".join(lines)


def p49_calibration_best(calibration: list[dict[str, str]], source: str, horizon: int) -> tuple[str, str]:
    rows = [row for row in calibration if row.get("source") == source and str(row.get("horizon")) == str(horizon)]
    if not rows:
        return "", ""
    best_rankic = max(rows, key=lambda row: as_float(row.get("mean_board_neutral_rankic")))
    best_net = max(rows, key=lambda row: as_float(row.get("mean_net_long_only_return")))
    return best_rankic.get("policy", ""), best_net.get("policy", "")


def p48_rankic_lift(p48: list[dict[str, str]], horizon: int) -> tuple[float, float, float]:
    global_row = find(p48, horizon=horizon, model="global_hgb")
    risk_row = find(p48, horizon=horizon, model="risk_weighted_hgb")
    guarded_row = find(p48, horizon=horizon, model="risk_guarded_calibrated")
    if not global_row or not risk_row or not guarded_row:
        return float("nan"), float("nan"), float("nan")
    global_rank = as_float(global_row.get("board_neutral_rankic_mean"))
    risk_lift = as_float(risk_row.get("board_neutral_rankic_mean")) - global_rank
    guarded_lift = as_float(guarded_row.get("board_neutral_rankic_mean")) - global_rank
    risk_net_lift = as_float(risk_row.get("mean_net_long_only_return")) - as_float(global_row.get("mean_net_long_only_return"))
    return risk_lift, guarded_lift, risk_net_lift


def p48_window_count(p48: list[dict[str, str]]) -> int:
    counts = [int(as_float(row.get("windows"))) for row in p48 if str(row.get("horizon")) in {"20", "30"}]
    return min(counts) if counts else 0


def main() -> None:
    args = parse_args()
    p47 = read_csv(Path(args.p47_selection))
    drawdown = read_csv(Path(args.p49_drawdown))
    calibration = read_csv(Path(args.p49_calibration))
    stability = read_csv(Path(args.p49_stability))
    risk_gate = read_csv(Path(args.p49_risk_gate))
    p48 = read_csv(Path(args.p48_summary))

    final_rows: list[dict[str, object]] = []
    for horizon in [20, 30]:
        p47_research = find(p47, horizon=horizon, decision_type="rankic_leader")
        p47_guarded = find(p47, horizon=horizon, decision_type="deployment_guarded")
        p49_drawdown = find(drawdown, horizon=horizon, decision_type="drawdown_aware_leader")
        p49_guarded = find(drawdown, horizon=horizon, decision_type="guarded_deployment")
        p49_stability = find(stability, source="p46_1000", horizon=horizon)
        best_cal_rankic, best_cal_net = p49_calibration_best(calibration, "p46_1000", horizon)
        gate = find(risk_gate, source="p46_1000", horizon=horizon)
        p48_risk_lift, p48_guarded_lift, p48_risk_net_lift = p48_rankic_lift(p48, horizon)
        final_rows.append(
            {
                "horizon": horizon,
                "research_model": p47_research.get("selected_model", "") if p47_research else "",
                "drawdown_model": p49_drawdown.get("selected_model", "") if p49_drawdown else "",
                "stability_model": p49_stability.get("selected_model", "") if p49_stability else "",
                "deployment_model": p47_guarded.get("selected_model", "") if p47_guarded else "",
                "guarded_model": p49_guarded.get("selected_model", "") if p49_guarded else "",
                "walkforward_best_rankic_policy": best_cal_rankic,
                "walkforward_best_net_policy": best_cal_net,
                "risk_gate_mean_shrinkage": as_float(gate.get("mean_selected_guard_shrinkage")) if gate else float("nan"),
                "risk_gate_top_risk_delta": as_float(gate.get("mean_guarded_minus_risk_weighted_top_risk")) if gate else float("nan"),
                "p48_3000_risk_rankic_lift": p48_risk_lift,
                "p48_3000_guarded_rankic_lift": p48_guarded_lift,
                "p48_3000_risk_net_lift": p48_risk_net_lift,
            }
        )

    p48_windows = p48_window_count(p48)
    p48_status = "full 5-window rolling" if p48_windows >= 5 else f"{p48_windows}-window partial"
    lines = [
        "# P49 Integrated Benchmark Selector",
        "",
        "目的：把 P47/P49 的分散审计合成最终可答辩口径。",
        "",
        "## Final Recommendation",
        "",
        markdown_table(
            final_rows,
            [
                "horizon",
                "research_model",
                "drawdown_model",
                "stability_model",
                "deployment_model",
                "walkforward_best_rankic_policy",
                "walkforward_best_net_policy",
                "risk_gate_mean_shrinkage",
                "risk_gate_top_risk_delta",
                "p48_3000_risk_rankic_lift",
                "p48_3000_risk_net_lift",
            ],
        ),
        "",
        "## Interpretation",
        "",
        "- Research benchmark: use `risk_weighted_hgb` for h20/h30 because RankIC, drawdown-aware score, and top-k stability all support it on P46.",
        "- Deployment/demo benchmark: use `risk_guarded_calibrated` because validation-learned risk gate reduces top risk with small RankIC cost.",
        "- Horizon-specific walk-forward calibration is a negative result so far: it does not beat fixed `risk_weighted_hgb` on P46.",
        f"- P48 3000-pool status: `{p48_status}`. It supports RankIC lift and positive net-return lift for h20/h30; h30 is the stronger scale-effect result.",
        "- Deployment still needs P50 because the old guarded model lowers low-price/ST-like exposure but leaks into low-liquidity names.",
    ]
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {output}")


if __name__ == "__main__":
    main()
