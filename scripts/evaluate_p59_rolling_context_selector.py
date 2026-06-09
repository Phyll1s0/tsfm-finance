from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]


MODEL_ALIASES = {
    "short_only": "short_only",
    "long_only": "long_only",
    "global_gate": "global_gate",
    "horizon_gate": "horizon_gate",
    "horizon_specific_val_selected": "horizon_gate",
    "guard_global_gate_std_delta_high_q0.20": "guarded_gate",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "P59 rolling actual-style selector for P58 short/long/multi-resolution context experts. "
            "The selector chooses among experts using only past date-level RankIC, optionally delayed by horizon."
        )
    )
    parser.add_argument(
        "--rankic-csv",
        default=str(PROJECT_ROOT / "results" / "metrics" / "p58_horizon_gate_slices_rankic_by_date.csv"),
    )
    parser.add_argument(
        "--guard-rankic-csv",
        default=str(PROJECT_ROOT / "results" / "metrics" / "p58_guarded_context_gate_rankic_by_date.csv"),
    )
    parser.add_argument("--include-guard", action="store_true")
    parser.add_argument("--lookbacks", type=int, nargs="+", default=[40, 80, 120])
    parser.add_argument("--risk-penalties", type=float, nargs="+", default=[0.0, 0.25])
    parser.add_argument("--min-history", type=int, default=20)
    parser.add_argument("--fallbacks", nargs="+", default=["horizon_gate", "short_only"])
    parser.add_argument("--no-horizon-embargo", action="store_true")
    parser.add_argument("--horizon-score-weights", type=float, nargs="+", default=[0.25, 0.50, 2.00, 2.50])
    parser.add_argument("--output-prefix", default="p59_rolling_context_selector")
    return parser.parse_args()


def normalize_model_name(name: str) -> str:
    if name.startswith("global_val_selected:"):
        return "global_gate"
    return MODEL_ALIASES.get(name, name)


def load_rankic(args: argparse.Namespace) -> pd.DataFrame:
    frames = [pd.read_csv(args.rankic_csv)]
    if args.include_guard and Path(args.guard_rankic_csv).exists():
        frames.append(pd.read_csv(args.guard_rankic_csv))
    frame = pd.concat(frames, ignore_index=True)
    frame["model"] = frame["model"].map(normalize_model_name)
    frame["horizon"] = frame["horizon"].astype(int)
    frame["origin_date"] = pd.to_datetime(frame["origin_date"], errors="coerce")
    frame["rankic"] = pd.to_numeric(frame["rankic"], errors="coerce")
    frame["asset_count"] = pd.to_numeric(frame["asset_count"], errors="coerce")
    frame = frame.dropna(subset=["origin_date", "rankic", "model", "horizon"])
    frame = (
        frame.groupby(["model", "horizon", "origin_date"], as_index=False)
        .agg(rankic=("rankic", "mean"), asset_count=("asset_count", "mean"))
        .sort_values(["horizon", "origin_date", "model"])
    )
    return frame


def half_year_label(date: pd.Timestamp) -> str:
    return f"{date.year}H{1 if int(date.month) <= 6 else 2}"


def static_baselines(frame: pd.DataFrame) -> pd.DataFrame:
    return frame.copy()


def rolling_selector(
    frame: pd.DataFrame,
    *,
    lookback: int,
    min_history: int,
    risk_penalty: float,
    fallback_model: str,
    horizon_embargo: bool,
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for horizon, hframe in frame.groupby("horizon", sort=True):
        pivot = hframe.pivot_table(index="origin_date", columns="model", values="rankic", aggfunc="mean").sort_index()
        asset_count = hframe.groupby("origin_date")["asset_count"].mean().reindex(pivot.index)
        dates = list(pivot.index)
        embargo = int(horizon) if horizon_embargo else 0
        if fallback_model not in pivot.columns:
            raise ValueError(f"fallback model {fallback_model!r} missing from horizon {horizon}")
        for idx, date in enumerate(dates):
            history_end = idx - embargo
            selected = fallback_model
            selected_score = math.nan
            selected_history = 0
            if history_end > 0:
                history = pivot.iloc[max(0, history_end - lookback) : history_end]
                stats: list[tuple[float, str, int]] = []
                for model in pivot.columns:
                    values = history[model].dropna()
                    if len(values) >= min_history:
                        score = float(values.mean() - risk_penalty * values.std(ddof=0))
                        stats.append((score, str(model), int(len(values))))
                if stats:
                    selected_score, selected, selected_history = max(stats, key=lambda item: (item[0], item[1]))
            rows.append(
                {
                    "selector": f"rolling_lb{lookback}_penalty{risk_penalty:g}_fallback_{fallback_model}",
                    "horizon": int(horizon),
                    "origin_date": date,
                    "rankic": float(pivot.loc[date, selected]),
                    "asset_count": float(asset_count.loc[date]),
                    "selected_model": selected,
                    "selection_score": selected_score,
                    "history_dates": selected_history,
                    "lookback": int(lookback),
                    "risk_penalty": float(risk_penalty),
                    "fallback_model": fallback_model,
                    "horizon_embargo": bool(horizon_embargo),
                }
            )
    return pd.DataFrame(rows)


def summarize(frame: pd.DataFrame, weights_by_horizon: dict[int, float], model_col: str) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for model, model_frame in frame.groupby(model_col, sort=False):
        values: dict[int, float] = {}
        positives: dict[int, float] = {}
        counts: dict[int, int] = {}
        for horizon, hframe in model_frame.groupby("horizon", sort=True):
            h = int(horizon)
            values[h] = float(hframe["rankic"].mean())
            positives[h] = float((hframe["rankic"] > 0).mean())
            counts[h] = int(len(hframe))
        pairs = [(value, weights_by_horizon.get(horizon, 1.0)) for horizon, value in values.items()]
        weighted = sum(value * weight for value, weight in pairs) / max(sum(weight for _, weight in pairs), 1e-8)
        rows.append(
            {
                "model": model,
                "rankic_weighted": float(weighted),
                "rankic_macro": float(np.nanmean(list(values.values()))),
                **{f"h{h}_rankic_mean": values.get(h, np.nan) for h in sorted(weights_by_horizon)},
                **{f"h{h}_positive_rate": positives.get(h, np.nan) for h in sorted(weights_by_horizon)},
                **{f"h{h}_date_count": counts.get(h, 0) for h in sorted(weights_by_horizon)},
            }
        )
    return pd.DataFrame(rows).sort_values("rankic_weighted", ascending=False)


def summarize_slices(frame: pd.DataFrame, model_col: str) -> pd.DataFrame:
    out = frame.copy()
    out["test_slice"] = out["origin_date"].map(half_year_label)
    rows: list[dict[str, object]] = []
    for (model, test_slice, horizon), group in out.groupby([model_col, "test_slice", "horizon"], sort=True):
        rows.append(
            {
                "model": model,
                "test_slice": test_slice,
                "horizon": int(horizon),
                "mean_rankic": float(group["rankic"].mean()),
                "positive_rate": float((group["rankic"] > 0).mean()),
                "date_count": int(len(group)),
                "mean_asset_count": float(group["asset_count"].mean()),
            }
        )
    return pd.DataFrame(rows)


def selection_frequency(rolling: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for (selector, horizon), group in rolling.groupby(["selector", "horizon"], sort=True):
        total = max(len(group), 1)
        for selected_model, selected_group in group.groupby("selected_model", sort=True):
            rows.append(
                {
                    "selector": selector,
                    "horizon": int(horizon),
                    "selected_model": selected_model,
                    "date_count": int(len(selected_group)),
                    "selection_rate": float(len(selected_group) / total),
                    "mean_rankic_when_selected": float(selected_group["rankic"].mean()),
                }
            )
    return pd.DataFrame(rows)


def fmt(value: object) -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "nan"
    if not np.isfinite(number):
        return "nan"
    return f"{number:.6f}"


def write_report(
    path: Path,
    static_summary: pd.DataFrame,
    rolling_summary: pd.DataFrame,
    slice_summary: pd.DataFrame,
    freq: pd.DataFrame,
    args: argparse.Namespace,
) -> None:
    best_static = static_summary.iloc[0].to_dict()
    best_rolling = rolling_summary.iloc[0].to_dict()
    lines = [
        "# P59 Rolling Context Selector",
        "",
        "P59 evaluates an actual-style selector on top of P58. It does not retrain the Transformer.",
        "For each horizon/date, it selects among short-only, long-only, global gate, horizon gate and optionally guarded gate using only past date-level RankIC.",
        "",
        "Important protocol note: this is an online adaptation audit, not a pure frozen static benchmark. Horizon embargo is enabled unless explicitly disabled, so h20/h30 cannot use labels from still-unfinished future return windows.",
        "",
        "## Protocol",
        "",
        f"- include guard candidate: `{bool(args.include_guard)}`",
        f"- lookbacks: `{args.lookbacks}` trading dates",
        f"- risk penalties: `{args.risk_penalties}` using mean - penalty * std",
        f"- min history: `{args.min_history}` dates",
        f"- fallbacks: `{args.fallbacks}`",
        f"- horizon embargo: `{not bool(args.no_horizon_embargo)}`",
        "",
        "## Overall Static Baselines",
        "",
        "| model | weighted | macro | h1 | h5 | h20 | h30 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in static_summary.to_dict("records"):
        lines.append(
            f"| {row['model']} | {fmt(row['rankic_weighted'])} | {fmt(row['rankic_macro'])} | "
            f"{fmt(row.get('h1_rankic_mean'))} | {fmt(row.get('h5_rankic_mean'))} | "
            f"{fmt(row.get('h20_rankic_mean'))} | {fmt(row.get('h30_rankic_mean'))} |"
        )
    lines.extend(
        [
            "",
            "## Overall Rolling Policies",
            "",
            "| selector | weighted | macro | h1 | h5 | h20 | h30 |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for row in rolling_summary.head(12).to_dict("records"):
        lines.append(
            f"| {row['model']} | {fmt(row['rankic_weighted'])} | {fmt(row['rankic_macro'])} | "
            f"{fmt(row.get('h1_rankic_mean'))} | {fmt(row.get('h5_rankic_mean'))} | "
            f"{fmt(row.get('h20_rankic_mean'))} | {fmt(row.get('h30_rankic_mean'))} |"
        )
    lines.extend(
        [
            "",
            "## Best Comparison",
            "",
            "| item | model | weighted | h5 | h20 | h30 |",
            "|---|---|---:|---:|---:|---:|",
            f"| best static | {best_static['model']} | {fmt(best_static['rankic_weighted'])} | {fmt(best_static.get('h5_rankic_mean'))} | {fmt(best_static.get('h20_rankic_mean'))} | {fmt(best_static.get('h30_rankic_mean'))} |",
            f"| best rolling | {best_rolling['model']} | {fmt(best_rolling['rankic_weighted'])} | {fmt(best_rolling.get('h5_rankic_mean'))} | {fmt(best_rolling.get('h20_rankic_mean'))} | {fmt(best_rolling.get('h30_rankic_mean'))} |",
            "",
            "## Slice Check",
            "",
            "Below are weighted-by-horizon slice means for the top rolling selector versus the best static selector.",
            "",
            "| slice | model | weighted | h1 | h5 | h20 | h30 |",
            "|---|---|---:|---:|---:|---:|---:|",
        ]
    )
    keep_models = [str(best_static["model"]), str(best_rolling["model"])]
    slice_rows: list[dict[str, object]] = []
    weights = {1: 0.25, 5: 0.50, 20: 2.00, 30: 2.50}
    for (model, test_slice), group in slice_summary[slice_summary["model"].isin(keep_models)].groupby(["model", "test_slice"]):
        vals = {int(row["horizon"]): float(row["mean_rankic"]) for row in group.to_dict("records")}
        weighted = sum(vals.get(h, np.nan) * w for h, w in weights.items()) / sum(weights.values())
        slice_rows.append(
            {
                "model": model,
                "test_slice": test_slice,
                "weighted": weighted,
                **{f"h{h}": vals.get(h, np.nan) for h in weights},
            }
        )
    for row in sorted(slice_rows, key=lambda item: (item["test_slice"], item["model"])):
        lines.append(
            f"| {row['test_slice']} | {row['model']} | {fmt(row['weighted'])} | {fmt(row['h1'])} | "
            f"{fmt(row['h5'])} | {fmt(row['h20'])} | {fmt(row['h30'])} |"
        )
    lines.extend(
        [
            "",
            "## Selection Frequency",
            "",
            "| selector | horizon | selected model | rate | mean RankIC when selected |",
            "|---|---:|---|---:|---:|",
        ]
    )
    best_selector = str(best_rolling["model"])
    for row in freq[freq["selector"] == best_selector].sort_values(["horizon", "selection_rate"], ascending=[True, False]).to_dict("records"):
        lines.append(
            f"| {row['selector']} | {int(row['horizon'])} | {row['selected_model']} | "
            f"{float(row['selection_rate']):.2%} | {fmt(row['mean_rankic_when_selected'])} |"
        )
    static_w = float(best_static["rankic_weighted"])
    rolling_w = float(best_rolling["rankic_weighted"])
    if rolling_w > static_w:
        verdict = "Rolling selector improves the static P58 gate under this actual-style protocol."
    else:
        verdict = "Rolling selector does not beat the best static P58 gate; the safer conclusion is to keep P58 as a fixed validation-selected enhancement."
    lines.extend(["", "## Conclusion", "", verdict, ""])
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    out_dir = PROJECT_ROOT / "results" / "metrics"
    out_dir.mkdir(parents=True, exist_ok=True)
    weights = {h: w for h, w in zip([1, 5, 20, 30], args.horizon_score_weights)}

    rankic = load_rankic(args)
    static = static_baselines(rankic)
    rolling_frames = []
    for lookback in args.lookbacks:
        for penalty in args.risk_penalties:
            for fallback in args.fallbacks:
                rolling_frames.append(
                    rolling_selector(
                        rankic,
                        lookback=lookback,
                        min_history=args.min_history,
                        risk_penalty=penalty,
                        fallback_model=fallback,
                        horizon_embargo=not args.no_horizon_embargo,
                    )
                )
    rolling = pd.concat(rolling_frames, ignore_index=True)

    static_summary = summarize(static.rename(columns={"model": "static_model"}), weights, "static_model")
    rolling_summary = summarize(rolling, weights, "selector")
    combined_for_slices = pd.concat(
        [
            static.rename(columns={"model": "model"})[["model", "horizon", "origin_date", "rankic", "asset_count"]],
            rolling.rename(columns={"selector": "model"})[["model", "horizon", "origin_date", "rankic", "asset_count"]],
        ],
        ignore_index=True,
    )
    slice_summary = summarize_slices(combined_for_slices, "model")
    freq = selection_frequency(rolling)

    prefix = args.output_prefix
    rolling.to_csv(out_dir / f"{prefix}_rankic_by_date.csv", index=False)
    static_summary.to_csv(out_dir / f"{prefix}_static_summary.csv", index=False)
    rolling_summary.to_csv(out_dir / f"{prefix}_rolling_summary.csv", index=False)
    slice_summary.to_csv(out_dir / f"{prefix}_slice_summary.csv", index=False)
    freq.to_csv(out_dir / f"{prefix}_selection_frequency.csv", index=False)
    write_report(out_dir / f"{prefix}_report.md", static_summary, rolling_summary, slice_summary, freq, args)
    print(f"[p59] wrote {out_dir / (prefix + '_report.md')}")


if __name__ == "__main__":
    main()
