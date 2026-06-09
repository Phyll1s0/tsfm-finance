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
        description="P58.1 choose a separate validation-selected context gate/blend candidate for each horizon."
    )
    parser.add_argument(
        "--val-candidates",
        default=str(PROJECT_ROOT / "results" / "metrics" / "p57_common_full_context_gate_val_candidates.csv"),
    )
    parser.add_argument(
        "--test-candidates",
        default=str(PROJECT_ROOT / "results" / "metrics" / "p57_common_full_context_gate_test_candidates.csv"),
    )
    parser.add_argument("--horizon-score-weights", type=float, nargs="+", default=[0.25, 0.50, 2.00, 2.50])
    parser.add_argument("--output-prefix", default="p58_horizon_specific_context_gate")
    return parser.parse_args()


def fmt(value: object) -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return ""
    if not np.isfinite(number):
        return ""
    return f"{number:.6f}"


def horizon_columns(frame: pd.DataFrame) -> list[tuple[int, str]]:
    out: list[tuple[int, str]] = []
    for column in frame.columns:
        if column.startswith("h") and column.endswith("_rankic_mean"):
            raw = column.removeprefix("h").removesuffix("_rankic_mean")
            if raw.isdigit():
                out.append((int(raw), column))
    return sorted(out)


def weighted_mean(values: dict[int, float], weights: dict[int, float]) -> float:
    pairs = [(value, weights.get(horizon, 1.0)) for horizon, value in values.items() if np.isfinite(value)]
    if not pairs:
        return float("nan")
    denom = sum(weight for _, weight in pairs)
    return float(sum(value * weight for value, weight in pairs) / max(denom, 1e-8))


def choose_by_horizon(val: pd.DataFrame, test: pd.DataFrame, weights: dict[int, float]) -> tuple[pd.DataFrame, pd.DataFrame]:
    test_by_model = test.set_index("model")
    selection_rows: list[dict[str, object]] = []
    chosen_test_values: dict[int, float] = {}
    chosen_val_values: dict[int, float] = {}
    for horizon, column in horizon_columns(val):
        ranked = val.dropna(subset=[column]).sort_values(
            [column, "rankic_weighted", "rankic_macro", "model"],
            ascending=[False, False, False, True],
        )
        if ranked.empty:
            continue
        chosen = ranked.iloc[0]
        model = str(chosen["model"])
        test_row = test_by_model.loc[model] if model in test_by_model.index else pd.Series(dtype=object)
        val_value = float(chosen[column])
        test_value = float(test_row.get(column, np.nan))
        chosen_val_values[horizon] = val_value
        chosen_test_values[horizon] = test_value
        selection_rows.append(
            {
                "horizon": horizon,
                "selected_model": model,
                "val_rankic": val_value,
                "test_rankic": test_value,
                "val_weighted_of_model": float(chosen.get("rankic_weighted", np.nan)),
                "test_weighted_of_model": float(test_row.get("rankic_weighted", np.nan)),
            }
        )

    summary_rows: list[dict[str, object]] = []
    for model in ["short_only", "long_only"]:
        row = test_by_model.loc[model] if model in test_by_model.index else pd.Series(dtype=object)
        values = {horizon: float(row.get(column, np.nan)) for horizon, column in horizon_columns(test)}
        summary_rows.append(
            {
                "model": model,
                "selection": "single_candidate",
                "rankic_weighted": weighted_mean(values, weights),
                "rankic_macro": float(np.nanmean(list(values.values()))),
                **{f"h{horizon}_rankic_mean": value for horizon, value in values.items()},
            }
        )

    global_model = str(val.sort_values(["rankic_weighted", "rankic_macro"], ascending=False).iloc[0]["model"])
    row = test_by_model.loc[global_model]
    values = {horizon: float(row.get(column, np.nan)) for horizon, column in horizon_columns(test)}
    summary_rows.append(
        {
            "model": f"global_val_selected:{global_model}",
            "selection": "global_validation_weighted",
            "rankic_weighted": weighted_mean(values, weights),
            "rankic_macro": float(np.nanmean(list(values.values()))),
            **{f"h{horizon}_rankic_mean": value for horizon, value in values.items()},
        }
    )

    summary_rows.append(
        {
            "model": "horizon_specific_val_selected",
            "selection": "per_horizon_validation",
            "rankic_weighted": weighted_mean(chosen_test_values, weights),
            "rankic_macro": float(np.nanmean(list(chosen_test_values.values()))),
            **{f"h{horizon}_rankic_mean": value for horizon, value in chosen_test_values.items()},
        }
    )
    return pd.DataFrame(selection_rows), pd.DataFrame(summary_rows).sort_values("rankic_weighted", ascending=False)


def write_report(path: Path, selection: pd.DataFrame, summary: pd.DataFrame) -> None:
    best = summary.iloc[0].to_dict() if not summary.empty else {}
    lines = [
        "# P58.1 Horizon-specific Context Gate",
        "",
        "This audit keeps the P57.8 short/long context predictions fixed, but chooses a separate blend/gate candidate for each horizon using validation only.",
        "",
        "## Horizon Selection",
        "",
        "| horizon | selected model | val RankIC | test RankIC |",
        "|---:|---|---:|---:|",
    ]
    for row in selection.sort_values("horizon").to_dict("records"):
        lines.append(
            "| {horizon} | {model} | {val} | {test} |".format(
                horizon=int(row["horizon"]),
                model=row["selected_model"],
                val=fmt(row["val_rankic"]),
                test=fmt(row["test_rankic"]),
            )
        )
    lines.extend(
        [
            "",
            "## Test Summary",
            "",
            "| model | selection | weighted | macro | h1 | h5 | h20 | h30 |",
            "|---|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for row in summary.to_dict("records"):
        lines.append(
            "| {model} | {selection} | {weighted} | {macro} | {h1} | {h5} | {h20} | {h30} |".format(
                model=row["model"],
                selection=row["selection"],
                weighted=fmt(row["rankic_weighted"]),
                macro=fmt(row["rankic_macro"]),
                h1=fmt(row.get("h1_rankic_mean")),
                h5=fmt(row.get("h5_rankic_mean")),
                h20=fmt(row.get("h20_rankic_mean")),
                h30=fmt(row.get("h30_rankic_mean")),
            )
        )
    lines.extend(
        [
            "",
            "Interpretation:",
            "- This is still validation-only model selection, not test tuning.",
            "- If horizon-specific selection beats the global validation-selected gate, P58.3 should train a lightweight horizon-aware gate.",
            "- If it loses, P57.8's simpler global gate is safer for the final report.",
            "",
            f"Best test row: `{best.get('model', '')}` weighted={fmt(best.get('rankic_weighted'))}.",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    val = pd.read_csv(args.val_candidates)
    test = pd.read_csv(args.test_candidates)
    horizons = [horizon for horizon, _ in horizon_columns(val)]
    weights = {
        horizon: float(args.horizon_score_weights[idx])
        for idx, horizon in enumerate(horizons)
        if idx < len(args.horizon_score_weights)
    }
    selection, summary = choose_by_horizon(val, test, weights)

    metrics_dir = PROJECT_ROOT / "results" / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    selection_path = metrics_dir / f"{args.output_prefix}_selection.csv"
    summary_path = metrics_dir / f"{args.output_prefix}_summary.csv"
    report_path = metrics_dir / f"{args.output_prefix}_report.md"
    selection.to_csv(selection_path, index=False)
    summary.to_csv(summary_path, index=False)
    write_report(report_path, selection, summary)
    print(f"wrote {selection_path}")
    print(f"wrote {summary_path}")
    print(f"wrote {report_path}")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
